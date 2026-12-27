#pragma once

#include "strata/kernels/bf16_bits.hpp"
#include "s26_tsum.cuh"

namespace strata::kernels {

// Qwen4 Router, indexer and PLE. Keep the MMVF 256-thread pair order,
// but reduce only the eight live partials per column. A single barrier
// suffices because every LDS element has exactly one writer.
template<int T>
__device__ __forceinline__ void mmvf_2048_row(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                              float* __restrict__ y, int ldy, int index) {
    const auto* row = reinterpret_cast<const uint32_t*>(w) + index * 1024;
    __shared__ float part[T][8];
    // Two logical waves per physical wave, each with the original K stride.
#pragma unroll
    for (int t = threadIdx.x; t < 256; t += 128) {
        constexpr int P = s26ts::pow2_ceil(T);
        float sum[P]{};
#pragma unroll
        for (int i = t; i < 1024; i += 256) {
            const uint32_t both = row[i];
            const float a = f32_from_bf16(uint16_t(both)), b = f32_from_bf16(uint16_t(both >> 16));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float2 v = reinterpret_cast<const float2*>(x + k * 2048)[i];
                sum[k] = __fmaf_rn(b, v.y, __fmaf_rn(a, v.x, sum[k]));
            }
        }
        const int lane = t & 31;
        const float total = s26ts::tsum<P>(sum, lane);
        const int column = s26ts::tsum_token<P>(lane);
        if (column < T && lane == s26ts::tsum_lane<P>(column)) part[column][t / 32] = total;
    }
    const int t = threadIdx.x;
    __syncthreads();
    if (t < 8 * T) {
        const float v = s26ts::tplain<4>(part[t / 8][t % 8] + 0.0f);
        if ((t & 7) == 0) y[(t / 8) * ldy + index] = v;
    }
}

}  // namespace strata::kernels
