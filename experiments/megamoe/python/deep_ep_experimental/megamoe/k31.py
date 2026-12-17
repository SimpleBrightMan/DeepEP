# Copyright (c) 2026, Lu Lu

"""EP8 Kimi K3.1 prefill. The public entry takes prepared weights, BF16 X and precomputed routing."""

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


def _experts(latent, quantized, routed, shared, buffer, stats):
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
        latent_io=(x, scales.view(bs, H // 32), shared_y),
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


def k31_prefill(x, down, routed, shared, gamma, up, buffer, *, epsilon=1e-6, cumulative_stats=None):
    """Return BF16 [BS,7168]. All eight ranks must submit equal BS in the same order.

    down/up are ND (E4M3 [N,K], E8M0 [N,K/64,2]). Prepare routed and shared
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
    for (w, sf), n, k in ((down, LATENT, H), (up, H, LATENT)):
        if (
            w.shape != (n, k)
            or w.dtype != torch.float8_e4m3fn
            or sf.shape != (n, k // 64, 2)
            or sf.dtype != torch.float8_e8m0fnu
            or any(v.device != x.device or v.requires_grad or not v.is_contiguous() for v in (w, sf))
        ):
            raise ValueError(f"Expected contiguous MXFP8 [{n},{k}] and E8M0 [{n},{k // 64},2] on the input device")

    quantized = _quantize(x)
    latent = _project(quantized, down)
    routed_y, shared_y = _experts(latent, quantized, routed, shared, buffer, cumulative_stats)
    norm, sf, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
        routed_y, gamma, epsilon=epsilon, dst_type=torch.float8_e4m3fn
    )
    return _project((norm, sf.view(torch.float8_e8m0fnu)), up).add_(shared_y)
