// Copyright (c) 2026, Lu Lu
#pragma once

#include "reduce_common_regbase.h"
#include "mega_moe_token_quant.hpp"
#include "mega_moe_unpermute.hpp"
#include "../mega_moe_latent_prefill.hpp"

namespace MegaMoeOptimizedImpl {

// Use the same row assignment as Unpermute. No peer can contribute after
// the output handshake. Keep the BF16 rounding boundary before MX scaling.
__aicore__ inline void NormalizeLatent(const AivJobContext& job, uint32_t bs, GM_ADDR input, GM_ADDR gamma,
                                       float epsilon, GM_ADDR data, GM_ADDR scales)
{
    constexpr uint32_t width = LatentPrefill::Routed;
    constexpr uint32_t groups = width / 32;
    const auto rows = TilingByJobContext(bs, job.jobIndex, job.totalJobs, 1U);
    if (rows.count == 0U) return;

    GlobalTensor<bfloat16_t> x, g;
    GlobalTensor<uint8_t> out, sf;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma));
    out.SetGlobalBuffer(data);
    sf.SetGlobalBuffer(scales);

    // Unpermute drained its UB. Gamma stays in FP32 for every row on this core.
    LocalTensor<bfloat16_t> row(TPosition::VECCALC, 0, width);
    LocalTensor<float> gain(TPosition::VECCALC, 8192, width);
    LocalTensor<float> value(TPosition::VECCALC, 24576, width);
    LocalTensor<float> reduce(TPosition::VECCALC, 38912, 64);
    LocalTensor<float> sums(TPosition::VECCALC, 39168, 64);
    LocalTensor<float> sum(TPosition::VECCALC, 39424, 64);
    LocalTensor<uint8_t> quant(TPosition::VECCALC, 74240, width);
    LocalTensor<uint8_t> scale(TPosition::VECCALC, 78336, 128);
    LocalTensor<uint16_t> maxExp(TPosition::VECCALC, 78848, 128);
    LocalTensor<uint16_t> reciprocal(TPosition::VECCALC, 79360, 128);

    PipeBarrier<PIPE_ALL>();
    DataCopy(row, g, width);
    SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID0>();
    Cast(gain, row, RoundMode::CAST_NONE, width);
    SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID0>();
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    for (uint32_t i = 0; i < rows.count; ++i) {
        const uint32_t token = rows.start + i;
        DataCopy(row, x[token * width], width);
        SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID0>();
        Cast(value, row, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        __ubuf__ float* values = reinterpret_cast<__ubuf__ float*>(value.GetPhyAddr());
        __ubuf__ float* gains = reinterpret_cast<__ubuf__ float*>(gain.GetPhyAddr());
        __ubuf__ float* inverse = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
        // Match the CANN full-load kernel: fold 3584 as 2048 + 1536
        // before reducing, then refine the reciprocal standard deviation.
        NormCommon::NormCommonRegbase::CalculateSquareReduceSum<bfloat16_t>(row, sums, reduce, 1U, width, width, 2048U,
                                                                            8U);
        PipeBarrier<PIPE_V>();
        NormCommon::ComputeRstdNewtonRaphson<false, true>(sums, sum, 1U, epsilon, 1.0F / width, 64U);
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__
        {
            auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::RegTensor<float> v, inv, weight;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv, inverse);
            for (uint16_t j = 0; j < 56; ++j) {
                Reg::DataCopy(v, values + j * 64U);
                Reg::DataCopy(weight, gains + j * 64U);
                Reg::Mul(v, v, inv, mask);
                Reg::Mul(v, v, weight, mask);
                Reg::DataCopy(values + j * 64U, v, mask);
            }
        }
        PipeBarrier<PIPE_V>();
        Cast(row, value, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        MegaMoeImpl::Mxfp8::ComputeFp8Token<bfloat16_t, fp8_e4m3fn_t>(
            reinterpret_cast<__ubuf__ bfloat16_t*>(row.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(scale.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(reciprocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int8_t*>(quant.GetPhyAddr()), width, groups);
        SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID0>();
        SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID0>();
        DataCopy(out[token * width], quant, width);
        DataCopyPad(sf[token * groups], scale, DataCopyExtParams{1U, groups, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

// The up projection publishes one counter per 256-row M group after FIX.
// AIVs add completed groups while the Cube proceeds with later groups.
__aicore__ inline void AddLatentOutput(const AivJobContext& job, const MoeStageCommonConfig& shared,
                                       const Params& params, GM_ADDR upOutput, OptimizedAscendTimerDevice& timer)
{
    constexpr uint32_t width = LatentPrefill::Hidden;
    GlobalTensor<bfloat16_t> up, dst;
    up.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(upOutput));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
    LocalTensor<bfloat16_t> a(TPosition::VECCALC, 0, width);
    LocalTensor<bfloat16_t> b(TPosition::VECCALC, 16384, width);
    LocalTensor<float> r(TPosition::VECCALC, 32768, width);
    LocalTensor<float> s(TPosition::VECCALC, 65536, width);
    uint32_t last = ~0U;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    for (uint32_t token = job.jobIndex; token < shared.tokenNum; token += job.totalJobs) {
        const uint32_t group = token / L1_TILE_M_256;
        if (group != last) {
            const int wait = timer.BeginBoundary(OptimizedAscendTimer::AIV_LATENT_UP_WAIT);
            WaitForSharedExpertResult<L1_TILE_M_256>(shared, params, group, 0U);
            timer.EndBoundary(OptimizedAscendTimer::AIV_LATENT_UP_WAIT, wait);
            last = group;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID0>();
        DataCopy(a, up[token * width], width);
        DataCopy(b, dst[token * width], width);
        SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID0>();
        Cast(r, a, RoundMode::CAST_NONE, width);
        Cast(s, b, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        Add(r, r, s, width);
        PipeBarrier<PIPE_V>();
        Cast(a, r, RoundMode::CAST_RINT, width);
        SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID0>();
        DataCopy(dst[token * width], a, width);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}
}  // namespace MegaMoeOptimizedImpl
