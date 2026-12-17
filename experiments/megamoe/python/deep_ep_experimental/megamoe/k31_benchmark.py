# Copyright (c) 2026, Lu Lu

"""torchrun EP8 accuracy check and full K3.1 prefill event benchmark."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics

from . import StoreGroup, SymmBuffer, transform_weights_for_mega_moe
from .k31 import (
    EP,
    EXPERTS,
    H,
    INTERMEDIATE,
    LATENT,
    LOCAL_EXPERTS,
    SHARED,
    TOPK,
    _experts,
    _project,
    _quantize,
    k31_prefill,
    prepare_k31_projections,
    prepare_k31_shared,
)


def summarize(per_rank_us, bs, peak_tflops):
    """Useful FLOPs per rank averaged over EP. Include all six GEMMs, no padding or dequant work."""
    if len(per_rank_us) != EP or not per_rank_us[0] or len({len(row) for row in per_rank_us}) != 1:
        raise ValueError("Expected matching nonempty timings from eight ranks")
    if not math.isfinite(peak_tflops) or peak_tflops <= 0 or bs <= 256:
        raise ValueError("Invalid peak or prefill BS")
    if any(not 0 < t < math.inf for row in per_rank_us for t in row):
        raise ValueError("Invalid NPU time")
    rounds = [max(times) for times in zip(*per_rank_us)]
    mean = statistics.mean(rounds)
    flops = bs * (4 * H * LATENT + 6 * LATENT * INTERMEDIATE * TOPK + 6 * H * SHARED)
    tflops = flops / (mean * 1e6)
    return dict(
        bs_per_rank=bs,
        ep=EP,
        scope="bf16_input_to_bf16_add_precomputed_topk",
        mean_rank_max_us=mean,
        median_rank_max_us=statistics.median(rounds),
        per_rank_us=per_rank_us,
        useful_flops_per_rank=flops,
        tokens_per_sec_ep=EP * bs * 1e6 / mean,
        tflops_per_rank=tflops,
        peak_tflops_per_rank=peak_tflops,
        mfu_percent=100 * tflops / peak_tflops,
    )


def _raw_experts(ids, layer, seed):
    """Generate any subset of the global W4 weights independently of rank and packing order."""
    import numpy as np

    n, k = ((2 * INTERMEDIATE, LATENT), (LATENT, INTERMEDIATE))[layer]
    data = np.empty((len(ids), n, k // 2), dtype=np.uint8)
    scales = np.empty((len(ids), n, k // 64, 2), dtype=np.uint8)
    for i, expert in enumerate(ids):
        rng = np.random.default_rng([seed, int(expert), layer])
        data[i] = rng.integers(0, 256, data[i].shape, dtype=np.uint8)
        scales[i] = rng.integers(118, 121, scales[i].shape, dtype=np.uint8)
    return data, scales


def _weights(rank, seed):
    import torch

    torch.manual_seed(seed)

    def matrix(n, k):
        return _quantize(torch.randn((n, k), device="npu", dtype=torch.bfloat16) / math.sqrt(k))

    def local(layer):
        ids = range(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS)
        data, scale = _raw_experts(ids, layer, seed)
        return torch.from_numpy(data).npu(), torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)

    down, up = matrix(LATENT, H), matrix(H, LATENT)
    gamma = torch.linspace(0.8, 1.2, LATENT, device="npu").bfloat16()
    raw_shared = (matrix(2 * SHARED, H), matrix(H, SHARED))
    shared = prepare_k31_shared(*raw_shared)
    routed = transform_weights_for_mega_moe(local(0), local(1), layout="tiled", keep_planar=False)
    return down, routed, shared, gamma, up, raw_shared


def _expanded(expert, layer, seed):
    """Independent ND oracle. Decode each nibble using the reference E2M1 table, bypassing NZ and AIV0."""
    import numpy as np
    import torch
    from .reference import FP4, fp8_encode

    data, scale = _raw_experts([expert], layer, seed)
    byte = np.arange(256)
    lut = fp8_encode(FP4[np.stack((byte & 15, byte >> 4), axis=1)])
    nd = lut[data[0]].reshape(data.shape[1], -1)
    return torch.from_numpy(nd).npu().view(torch.float8_e4m3fn), torch.from_numpy(scale[0]).npu().view(
        torch.float8_e8m0fnu
    )


def _reference(x, ids, weights, down, gamma, up, raw_shared, seed):
    import torch
    import torch_npu

    def ffn(inputs, first, second):
        gate, linear = _project(inputs, first).float().chunk(2, dim=-1)
        gate = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
        act = (gate * (25.0 * torch.tanh(linear / 25.0))).bfloat16()
        return _project(_quantize(act), second)

    q = _quantize(x)
    shared = ffn(q, *raw_shared)
    latent = _project(q, down)
    result = torch.zeros_like(latent, dtype=torch.float32)
    for row, experts in enumerate(ids):
        token = _quantize(latent[row : row + 1])
        for expert, prob in zip(experts, weights[row]):
            value = ffn(token, _expanded(expert, 0, seed), _expanded(expert, 1, seed))
            result[row : row + 1].add_(value.float(), alpha=float(prob))
    routed = result.bfloat16()
    norm, _ = torch_npu.npu_rms_norm(routed, gamma, epsilon=1e-6)
    return routed, shared, _project(_quantize(norm), up) + shared


def _check(group, call, x, ids, weights, params, buffer, args, native):
    import numpy as np
    import torch
    from .reference import error_metrics

    counts = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device="npu")
    baseline = call(overlap=False)
    y = call(counts)
    down, routed, shared, gamma, up, raw_shared = params
    q = _quantize(x)
    ry, sy = _experts(x.new_empty((args.bs, LATENT)), q, routed, shared, buffer, None, native=native)
    torch.npu.synchronize()
    all_counts = group.all_gather(np.bincount(ids.ravel(), minlength=EXPERTS).tolist(), "route histogram")
    expected = np.sum(all_counts, axis=0).reshape(EP, LOCAL_EXPERTS)[group.rank()]
    selected = np.linspace(0, args.bs - 1, args.check_tokens, dtype=int)
    rows = torch.from_numpy(selected).npu()
    reference = _reference(x[rows], ids[selected], weights[selected], down, gamma, up, raw_shared, args.seed)
    metrics = {}
    for name, actual, target in zip(("routed", "shared", "output"), (ry, sy, y), reference):
        metrics[name] = error_metrics(actual[rows].float().cpu().numpy(), target.float().cpu().numpy())
    report = dict(
        standalone_error=error_metrics(y.float().cpu().numpy(), baseline.float().cpu().numpy()),
        rank=group.rank(),
        tokens=selected.tolist(),
        counts_equal=np.array_equal(counts.cpu().numpy(), expected),
        finite=bool(torch.isfinite(y).all().item()),
        matches_standalone=bool(torch.equal(y, baseline)),
        metrics=metrics,
    )
    return group.all_gather(report, "K3.1 sampled accuracy")


def _round_order(iters, compare):
    # Alternate AB/BA in a single queue to distribute clock drift between paths.
    for i in range(iters):
        if compare and i % 2 == 0:
            yield False
        yield True
        if compare and i % 2:
            yield False


def _measure(group, call, args):
    import torch

    events = [
        (overlap, torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
        for overlap in _round_order(args.iters, args.compare)
    ]
    for overlap in _round_order(args.warmup, args.compare):
        call(overlap=overlap)
    torch.npu.synchronize()
    group.barrier("prefill ready")
    for overlap, start, end in events:
        start.record()
        call(overlap=overlap)
        end.record()
    torch.npu.synchronize()
    reports = []
    for mode in (True, False) if args.compare else (True,):
        elapsed = [start.elapsed_time(end) * 1000 for overlap, start, end in events if overlap == mode]
        reports.append(summarize(group.all_gather(elapsed, f"prefill overlap={mode}"), args.bs, args.peak_tflops))
    report = reports[0]
    if args.compare:
        report["standalone_projections"] = reports[1]
        report["latency_reduction_percent"] = 100 * (1 - report["mean_rank_max_us"] / reports[1]["mean_rank_max_us"])
    return report


def run(args, group):
    import torch
    from .benchmark import inputs

    rank = group.rank()
    if group.size() != EP or int(os.environ["LOCAL_WORLD_SIZE"]) != EP:
        raise ValueError("Use one node with eight local ranks")
    buffer = SymmBuffer(group, EXPERTS, args.bs, TOPK, LATENT, INTERMEDIATE, 1, ranks_per_node=EP)
    buffer.prepare(args.bs)
    config = dict(seed=args.seed, model=dict(num_experts=EXPERTS, num_topk=TOPK, hidden=H))
    data, ids, weights = inputs(config, rank, args.bs, args.routing, world=EP)
    x = torch.from_numpy(data * 5).npu().bfloat16()
    buffer.topk_idx.copy_(torch.from_numpy(ids))
    buffer.topk_weights.copy_(torch.from_numpy(weights))
    params = _weights(rank, args.seed)

    down, up = prepare_k31_projections(params[0], params[4], args.bs)

    def call(counts=None, *, overlap=True, timer=None):
        return k31_prefill(x, down, *params[1:4], up, buffer, cumulative_stats=counts, overlap=overlap, timer=timer)

    torch.npu.synchronize()
    group.barrier("K3.1 weights prepared")
    if rank == 0:
        print(f"EP8 BS={args.bs} {args.routing}, weights prepared", flush=True)
    checks = _check(group, call, x, ids, weights, params, buffer, args, down.native) if args.check_tokens else []
    if rank == 0 and checks:
        print(json.dumps(checks), flush=True)
    ok = all(
        row["finite"]
        and row["counts_equal"]
        and row["matches_standalone"]
        and all(m["finite"] and m["relative_rmse"] <= args.max_rrmse for m in row["metrics"].values())
        for row in checks
    )
    report = _measure(group, call, args) if ok else {}
    if ok and args.timer_dir is not None:
        # Capture a separate launch on every rank. Never fold these samples
        # into the event benchmark or compare absolute timestamps across ranks.
        if not buffer.timer_enabled:
            raise RuntimeError("--timer-dir requires DEEPEP_MEGAMOE_TIMER=ON")
        args.timer_dir.mkdir(parents=True, exist_ok=True)
        expected = call()
        timer = buffer.allocate_timer(bs=args.bs)
        torch.npu.synchronize()
        group.barrier("before K3.1 trace")
        actual = call(timer=timer)
        torch.npu.synchronize()
        if not torch.equal(actual, expected):
            raise RuntimeError("Timer changed the K3.1 result")
        from .timer.w4a8.k31 import write_core_csv

        raw = timer.cpu().numpy().astype("<i8", copy=False)
        write_core_csv(raw, args.timer_dir / f"rank_{rank}_cores.csv")
        with (args.timer_dir / f"rank_{rank}_npu_time.bin").open("xb") as stream:
            raw.tofile(stream)
        group.barrier("K3.1 trace saved")
    report.update(
        bs_per_rank=args.bs,
        ep=EP,
        accuracy_passed=ok if checks else None,
        backend=buffer.last_launched_backend,
        device=torch.npu.get_device_name(),
        seed=args.seed,
        routing=args.routing,
        warmup=args.warmup,
        iters=args.iters,
        max_rrmse=args.max_rrmse,
        checks=checks,
    )
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if ok:
            print(
                f"{report['backend']} {report['mean_rank_max_us']:.2f} us "
                f"{report['tflops_per_rank']:.2f} TFLOP/s/card MFU={report['mfu_percent']:.2f}%",
                flush=True,
            )
        if ok and args.compare:
            print(
                f"standalone projections {report['standalone_projections']['mean_rank_max_us']:.2f} us "
                f"latency reduction {report['latency_reduction_percent']:.2f}%",
                flush=True,
            )
    group.barrier("before teardown")
    buffer.destroy()
    return ok and report["backend"] == "mte_optimized"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timer-dir", type=Path, help="Save an additional per-core timer pass on all eight ranks")
    parser.add_argument("--bs", type=int, choices=(1024, 2048, 3072, 4096), default=3072)
    parser.add_argument("--compare", action="store_true", help="Interleave with two standalone NZ projections")
    parser.add_argument("--routing", choices=("balanced", "random"), default="balanced")
    parser.add_argument("--peak-tflops", required=True, type=float, help="Per-card dense FP8 peak")
    parser.add_argument("--check-tokens", type=int, default=2, help="Sample rows per rank. 0 skips accuracy.")
    parser.add_argument("--max-rrmse", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (
        0 <= args.check_tokens <= args.bs
        and args.warmup >= 1
        and args.iters >= 1
        and 0 < args.peak_tflops < math.inf
        and 0 < args.max_rrmse < math.inf
    ):
        parser.error("Invalid sample counts, tolerance or peak")
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    try:
        ok = run(args, group)
        group.close()
    except BaseException as exc:
        group.abort(str(exc))
        raise
    if not ok:
        raise RuntimeError("K3.1 accuracy or backend check failed")


if __name__ == "__main__":
    main()
