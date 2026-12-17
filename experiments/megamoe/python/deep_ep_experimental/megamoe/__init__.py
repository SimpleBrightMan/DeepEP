# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

from .api import SymmBuffer, bf16_mega_moe, fp8_fp4_mega_moe, mega_moe, transform_weights_for_mega_moe
from .weights import prepare_weights_for_mega_moe
from .k31 import k31_prefill, prepare_k31_projections, prepare_k31_shared
from deep_ep._store import StoreGroup

__all__ = [
    "SymmBuffer",
    "bf16_mega_moe",
    "StoreGroup",
    "mega_moe",
    "k31_prefill",
    "prepare_k31_projections",
    "prepare_k31_shared",
    "fp8_fp4_mega_moe",
    "transform_weights_for_mega_moe",
    "prepare_weights_for_mega_moe",
]
