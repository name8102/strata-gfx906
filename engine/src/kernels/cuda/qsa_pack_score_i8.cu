#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {
constexpr int IDX_DIM = 128, IDX_HEADS = 4;
static_assert(IDX_DIM == core::kCompiledGeometry.idx_key_dim && IDX_HEADS == core::kCompiledGeometry.idx_q_heads);

__global__ void score_pack_code_kernel(const float2* k, const float2* q, uint32_t* pk, uint32_t* pq, int64_t nk) {
    static_assert(qsa_score_i8_words == IDX_DIM / 4 + 4);
    const bool key = blockIdx.x < nk;
    const int64_t row = key ? blockIdx.x : blockIdx.x - nk;
    const int lane = threadIdx.x;
    const float2 v = (key ? k : q)[row * (IDX_DIM / 2) + lane];
    const auto round_half = [](float x) { return __half2float(__float2half(fminf(fmaxf(x, -65504.f), 65504.f))); };
    const float x = round_half(v.x), y = round_half(v.y);
    float amax = fmaxf(fabsf(x), fabsf(y));
    for (int o = 32; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 64));
    const float s = amax / 127.0f;
    const float den = s > 0.0f ? s : 1.0f;
    const auto code = [&](float z) { return (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(z / den)))) & 0xffu); };
    auto* out = (key ? pk : pq) + row * qsa_score_i8_words;
    const uint32_t lo = code(x) | (code(y) << 8);
    const uint32_t hi = __shfl_xor(lo, 1, 64);
    if ((lane & 1) == 0) out[lane / 2] = lo | (hi << 16);
    if (lane == 0) out[IDX_DIM / 4] = __builtin_bit_cast(uint32_t, s);
}
}  // namespace

void qsa_pack_score_i8(const float* pooled, const float* q, int64_t blocks, int64_t nq,
                          uint32_t* pk, uint32_t* pq, void* stream) {
    score_pack_code_kernel<<<static_cast<unsigned>(blocks + nq * IDX_HEADS), IDX_DIM / 2, 0,
                             static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float2*>(pooled), reinterpret_cast<const float2*>(q), pk, pq, blocks);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        std::fprintf(stderr, "qsa pack score codes: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
}  // namespace strata::kernels
