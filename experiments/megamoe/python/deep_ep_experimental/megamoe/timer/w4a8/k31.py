# Copyright (c) 2026, Lu Lu

"""Summarize one K3.1 timer launch without expanding sparse 4096-slot traces."""

from . import protocol as p


def core_metrics(raw, core):
    """All intervals use one physical core's clock. Issue spans can include stalls."""
    import numpy as np

    layout = p.layout_for_size(len(raw))
    if "K31_ROUTED" not in layout.names or not 0 <= core < p.N_CORE_COUNT:
        raise ValueError("Expected a K3.1 timer and a valid core slot")
    counters = core * layout.counters_per_core
    counts = layout.timing_counters + core * layout.dynamic_iter_per_core
    result = {"group": core // 3, "lane": ("AIC", "AIV0", "AIV1")[core % 3]}
    issues = []
    for i, name in enumerate([*p.FIXED_NAMES, *layout.names]):
        family = i - len(p.FIXED_NAMES)
        count = 1 if family < 0 else int(raw[counts + family])
        if not 0 <= count <= p.MAX_DYNAMIC_ITER:
            raise ValueError(f"core {core}: invalid {name} count {count}")
        first = i if family < 0 else len(p.FIXED_NAMES) + family * p.MAX_DYNAMIC_ITER
        offset = counters + 2 * first
        pairs = np.asarray(raw[offset : offset + 2 * count]).reshape(-1, 2)
        # Wait slots reuse the producing tile's index, including unwritten holes.
        valid = (pairs[:, 0] > 0) & (pairs[:, 1] > pairs[:, 0])
        result[name + "_us"] = float((pairs[valid, 1] - pairs[valid, 0]).sum()) / p.CYCLE_TO_US
        if name in ("AIC_GMM1_ISSUE", "AIC_GMM2_ISSUE"):
            base = layout.metadata_offset + 2 * (core * len(layout.names) + family) * p.MAX_DYNAMIC_ITER
            rows = np.asarray(raw[base + 1 : base + 2 * count : 2]) & 0xFFFFFFFF
            result[name + "_tiles"] = int(valid.sum())
            result[name + "_tile_rows"] = int(rows[valid].sum())
            issues.append(pairs[valid])
    # Both GEMMs share the Cube pipeline. Measure gaps in issue order on
    # this core only. Poll waits can overlap these gaps. Neither metric
    # measures Cube idle cycles or the execution time of a single tile.
    spans = np.concatenate(issues)
    spans = spans[spans[:, 0].argsort()]
    gaps = np.maximum(0, spans[1:, 0] - np.maximum.accumulate(spans[:-1, 1])) / p.CYCLE_TO_US
    long_gaps = gaps[gaps >= 3.0]
    result["AIC_GMM_ISSUE_gap_us"] = float(gaps.sum())
    result["AIC_GMM_ISSUE_max_gap_us"] = float(gaps.max(initial=0))
    result["AIC_GMM_ISSUE_gaps_ge_3us"] = int(long_gaps.size)
    result["AIC_GMM_ISSUE_gap_ge_3us_total_us"] = float(long_gaps.sum())
    return result


def write_core_csv(raw, path):
    import csv

    rows = [core_metrics(raw, core) for core in range(p.N_CORE_COUNT)]
    if not any(row["K31_ROUTED_us"] for row in rows):
        raise ValueError("Missing K3.1 routed spans. Check the timer-enabled kernel and Python versions.")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
