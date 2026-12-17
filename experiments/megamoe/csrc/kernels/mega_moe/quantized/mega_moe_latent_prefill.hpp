// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

namespace MegaMoeOptimizedImpl {

// EP8, TP1. Shared GMMs use a separate domain throughout the routed wave.
// Input and result are owned by the caller. Scratch contains BF16 gate/up,
// followed by contiguous E4M3 activation and E8M0 scale rows.
struct LatentPrefill {
    static constexpr int64_t Hidden = 7168;
    static constexpr int64_t Routed = 3584;
    static constexpr int64_t Intermediate = 3072;
    static constexpr int64_t Shared = 6144;
    static constexpr int64_t GateUpBytes = 2 * Shared * sizeof(uint16_t);
    static constexpr int64_t ScratchPerRow = GateUpBytes + Shared + Shared / 32;
};

}  // namespace MegaMoeOptimizedImpl
