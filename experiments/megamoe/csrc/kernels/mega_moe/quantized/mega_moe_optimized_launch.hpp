// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once
#include <cstdint>

// Passed to the launcher by the latent prefill entry only. Keep the 224-byte
// routing tiling independent of per-call full-width input and output addresses.
struct MegaMoeLatentIO {
    uint8_t* input;
    uint8_t* scale;
    uint8_t* output;
    uint8_t* scratch;
    uint8_t* down;
    uint8_t* downScale;
    uint8_t* up;
    uint8_t* upScale;
    uint8_t* gamma;
    float epsilon;
};

// Host 和 Bisheng 共享唯一入口声明；FP8 scale 非空时绕过输入量化。
extern "C" void mega_moe_optimized_kernel_do(uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4,
                                             uint8_t* context, uint8_t* x, uint8_t* x_scales, uint8_t* topk_ids,
                                             uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2,
                                             uint8_t* weight_scales1, uint8_t* weight_scales2, uint8_t* shared_weight1,
                                             uint8_t* shared_weight2, uint8_t* shared_weight_scales1,
                                             uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums,
                                             uint8_t* workspace, uint8_t* timer, const uint8_t* tiling_host,
                                             uint64_t ffts_addr, bool compute_replay, const MegaMoeLatentIO* latent);
