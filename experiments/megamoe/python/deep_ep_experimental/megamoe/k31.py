# Copyright (c) 2026, Lu Lu

"""EP8 Kimi K3.1 prefill. The public entry takes prepared weights, BF16 X and precomputed routing."""

from dataclasses import dataclass
import math

from .api import _run

EP = 8
H = 7168
LATENT = 3584
EXPERTS = 896
TOPK = 16
INTERMEDIATE = 3072
SHARED = 6144
LOCAL_EXPERTS = EXPERTS // EP


@dataclass(frozen=True)
class _Projection:
    weight: object
    scale: object
    group_list: object
    bs: int
    native: tuple


def _transpose_bytes(t, a, b):
    # torch_npu does not implement every transpose for E8M0. Preserve bits.
    import torch

    return t.view(torch.uint8).transpose(a, b).contiguous().view(t.dtype)


def _projection_layout(pair, n, k, *, grouped):
    """Accept model NZ [K,N] or canonical ND [N,K]. Convert only at weight loading."""
    import torch
    import torch_npu

    w, sf = pair
    if (
        w.dtype != torch.float8_e4m3fn
        or sf.dtype != torch.float8_e8m0fnu
        or w.device.type != "npu"
        or sf.device != w.device
        or any(t.requires_grad or not t.is_contiguous() for t in (w, sf))
    ):
        raise ValueError("Expected contiguous MXFP8 and E8M0 tensors on the same NPU")
    fmt = torch_npu.get_npu_format(w)
    if fmt == 2 and w.shape == (n, k) and sf.shape == (n, k // 64, 2):
        if not grouped:
            return torch_npu.npu_format_cast(w.unsqueeze(0), 29), sf.unsqueeze(0)
        return (
            torch_npu.npu_format_cast(_transpose_bytes(w, 0, 1).unsqueeze(0), 29),
            _transpose_bytes(sf, 0, 1).unsqueeze(0),
        )
    if fmt in (29, 51) and w.shape in ((1, k, n), (k, n)) and sf.shape == (*w.shape[:-2], k // 64, n, 2):
        if grouped:
            if w.ndim != 3:
                raise ValueError("GroupedMatmul requires a leading group dimension of one")
            return w, sf
        nd = torch_npu.npu_format_cast(w, 2).reshape(k, n)
        return (
            torch_npu.npu_format_cast(_transpose_bytes(nd, 0, 1).unsqueeze(0), 29),
            _transpose_bytes(sf.reshape(k // 64, n, 2), 0, 1).unsqueeze(0),
        )
    raise ValueError(f"Expected ND [{n},{k}] or NZ [K,N] with K={k}, N={n} and matching MX scales")


def prepare_k31_projections(down, up, bs):
    """Prepare model NZ or raw ND weights and a constant one-group prefix outside forward."""
    import torch

    if type(bs) is not int or bs <= 256 or down[0].device != up[0].device:
        raise ValueError("Expected a fixed prefill BS and two projections on the same NPU")
    dw, ds = _projection_layout(down, LATENT, H, grouped=True)
    uw, us = _projection_layout(up, H, LATENT, grouped=True)
    native = _projection_layout(down, LATENT, H, grouped=False)
    prefix = torch.full((1,), bs, dtype=torch.int64, device=dw.device)
    up_native = _projection_layout(up, H, LATENT, grouped=False)
    return _Projection(dw, ds, prefix, bs, native), _Projection(uw, us, prefix, bs, up_native)


def prepare_k31_shared(gate_up, down):
    """Convert model NZ [K,N] / scale [K/64,N,2] once for the shared Wave."""
    return (
        _projection_layout(gate_up, 2 * SHARED, H, grouped=False),
        _projection_layout(down, H, SHARED, grouped=False),
    )


def _grouped_project(inputs, proj):
    import torch
    import torch_npu

    x, sf = inputs
    return torch_npu.npu_grouped_matmul(
        [x],
        [proj.weight],
        scale=[proj.scale],
        per_token_scale=[sf],
        group_list=proj.group_list,
        split_item=3,
        group_type=0,
        group_list_type=0,
        output_dtype=torch.bfloat16,
    )[0]


def _quantize(x):
    import torch
    import torch_npu

    data, scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, block_size=32)
    return data, scale.view(torch.float8_e8m0fnu)


def _project(inputs, weight):
    import torch
    import torch_npu

    data, scale = inputs
    w, sf = weight
    return torch_npu.npu_quant_matmul(
        data,
        w.t(),
        sf.transpose(0, 1),
        pertoken_scale=scale,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )


def _experts(latent, quantized, routed, shared, buffer, stats, *, native=None, tail=None, timer=None):
    import torch

    x, scales = quantized
    bs = x.shape[0]
    shared_y = torch.empty((bs, H), dtype=torch.bfloat16, device=x.device)
    routed_y = torch.empty_like(latent)
    _run(
        latent,
        buffer.topk_idx[:bs],
        buffer.topk_weights[:bs],
        *routed,
        buffer,
        shared_l1_weights=shared[0],
        shared_l2_weights=shared[1],
        out=routed_y,
        cumulative_stats=stats,
        timer=timer,
        latent_io=(x, scales.view(bs, H // 32), shared_y),
        latent_down=native,
        latent_tail=tail,
    )
    return routed_y, shared_y


def _validate_buffer(buffer, bs):
    if (
        buffer.group.size() != EP
        or buffer.num_experts != EXPERTS
        or buffer.num_topk != TOPK
        or buffer.hidden != LATENT
        or buffer.intermediate_hidden != INTERMEDIATE
        or buffer.num_shared_experts != 1
        or buffer.mma_type != "fp8xfp4"
        or buffer.route_weight_before_quant
        or buffer.variable_token_counts
        or not 256 < bs <= buffer.num_max_tokens_per_rank
    ):
        raise ValueError("K3.1 prefill requires EP8 E896 K16 H3584 I3072 S1 W4A8 with fixed BS > 256")


def k31_prefill(
    x, down, routed, shared, gamma, up, buffer, *, epsilon=1e-6, cumulative_stats=None, overlap=True, timer=None
):
    """Return BF16 [BS,7168]. All eight ranks must submit equal BS in the same order.

    Use prepare_k31_projections for overlapped execution. Raw ND down/up
    still select the standalone MatMul path. Prepare routed and shared
    pairs with transform_weights_for_mega_moe, using shared=True for the latter.
    Fill the buffer's topk_idx and topk_weights before calling. Both FFNs use
    SiTU with gate/up softcaps 4 and 25. No residual enters the latent RMSNorm.
    """
    import torch
    import torch_npu

    if x.ndim != 2 or x.shape[1] != H or x.dtype != torch.bfloat16 or x.device != buffer.topk_idx.device:
        raise ValueError("x must be BF16 [BS,7168] on the buffer device")
    _validate_buffer(buffer, x.shape[0])
    if gamma.shape != (LATENT,) or gamma.dtype != x.dtype or gamma.device != x.device:
        raise ValueError("gamma must be BF16 [3584] on the input device")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if x.requires_grad or gamma.requires_grad:
        raise ValueError("K3.1 prefill is inference-only")
    prepared = isinstance(down, _Projection)
    if prepared != isinstance(up, _Projection):
        raise ValueError("Prepare both projections together")
    if prepared and (
        down.weight.shape != (1, H, LATENT)
        or up.weight.shape != (1, LATENT, H)
        or any(p.bs != x.shape[0] or p.weight.device != x.device for p in (down, up))
    ):
        raise ValueError("Projection order, BS or device differs from prepared projections")
    for (w, sf), n, k in () if prepared else ((down, LATENT, H), (up, H, LATENT)):
        if (
            w.shape != (n, k)
            or w.dtype != torch.float8_e4m3fn
            or sf.shape != (n, k // 64, 2)
            or sf.dtype != torch.float8_e8m0fnu
            or any(v.device != x.device or v.requires_grad or not v.is_contiguous() for v in (w, sf))
        ):
            raise ValueError(f"Expected contiguous MXFP8 [{n},{k}] and E8M0 [{n},{k // 64},2] on the input device")

    quantized = _quantize(x)
    native = down.native if prepared and overlap else None
    if native is not None:
        # Only shape/device are read by the plan. The native producer uses
        # the unused S1 result slot and does not read this tensor's data.
        latent = x.new_empty((x.shape[0], LATENT))
    else:
        latent = _grouped_project(quantized, down) if prepared else _project(quantized, down)
    tail = (*up.native, gamma, float(epsilon)) if native is not None else None
    routed_y, shared_y = _experts(
        latent, quantized, routed, shared, buffer, cumulative_stats, native=native, tail=tail, timer=timer
    )
    if tail is not None:
        return shared_y
    norm, sf, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
        routed_y, gamma, epsilon=epsilon, dst_type=torch.float8_e4m3fn
    )
    project = _grouped_project if prepared else _project
    return project((norm, sf.view(torch.float8_e8m0fnu)), up).add_(shared_y)
