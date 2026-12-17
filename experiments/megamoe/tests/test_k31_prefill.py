# Copyright (c) 2026, Lu Lu

from types import SimpleNamespace

import pytest

from deep_ep_experimental.megamoe.k31 import _validate_buffer
from deep_ep_experimental.megamoe.k31_benchmark import _round_order, summarize


def test_six_gemms_timed_with_slowest_rank_each_round():
    times = [[8000, 9000], [10000, 8000]] + [[8000, 8000]] * 6
    report = summarize(times, 4096, 864)
    assert report["mean_rank_max_us"] == 9500
    # [M,K,N] FLOPs with M=1 for both projections and shared FFN, M=16 for the routed FFN.
    expected = 2 * 4096 * (7168 * 3584 + 3584 * 7168 + 7168 * 12288 + 6144 * 7168 + 16 * (3584 * 6144 + 3072 * 3584))
    assert report["useful_flops_per_rank"] == expected
    assert report["mfu_percent"] == pytest.approx(100 * expected / (9500e-6 * 864e12))
    assert report["tokens_per_sec_ep"] == pytest.approx(8 * 4096 / 0.0095)


@pytest.mark.parametrize("bad", [[[1]] * 7, [[]] * 8, [[1]] * 7 + [[1, 2]], [[float("nan")]] * 8, [[0]] * 8])
def test_invalid_runs_do_not_report_mfu(bad):
    with pytest.raises(ValueError):
        summarize(bad, 4096, 864)


@pytest.mark.parametrize("peak", [0, -1, float("inf")])
def test_invalid_peak(peak):
    with pytest.raises(ValueError):
        summarize([[1]] * 8, 4096, peak)


def test_prefill_only():
    buf = SimpleNamespace(
        group=SimpleNamespace(size=lambda: 8),
        num_experts=896,
        num_topk=16,
        hidden=3584,
        intermediate_hidden=3072,
        num_shared_experts=1,
        mma_type="fp8xfp4",
        route_weight_before_quant=False,
        variable_token_counts=False,
        num_max_tokens_per_rank=4096,
    )
    for bs in (1024, 2048, 3072, 4096):
        _validate_buffer(buf, bs)
    for bs in (1, 256, 4097):
        with pytest.raises(ValueError):
            _validate_buffer(buf, bs)
    for key, value in (
        ("hidden", 7168),
        ("intermediate_hidden", 6144),
        ("num_topk", 8),
        ("num_shared_experts", 0),
        ("route_weight_before_quant", True),
        ("variable_token_counts", True),
        ("mma_type", "fp8xfp8"),
    ):
        with pytest.raises(ValueError):
            _validate_buffer(SimpleNamespace(**{**vars(buf), key: value}), 4096)


def test_paired_measurement_alternates_and_keeps_sample_counts():
    assert list(_round_order(3, False)) == [True, True, True]
    assert list(_round_order(3, True)) == [False, True, True, False, False, True]
    for iters in (1, 2, 29, 100):
        sequence = list(_round_order(iters, True))
        assert sequence.count(False) == sequence.count(True) == iters


@pytest.mark.parametrize("bs", [1024, 2048, 3072, 4096])
def test_prefill_mfu_uses_six_matmuls_and_excludes_gating(bs):
    report = summarize([[7500]] * 8, bs, 864)
    assert report["scope"] == "bf16_input_to_bf16_add_precomputed_topk"
    assert report["useful_flops_per_rank"] == bs * 1_423_966_208
    assert report["mfu_percent"] == pytest.approx(100 * bs * 1_423_966_208 / (7500e-6 * 864e12))
