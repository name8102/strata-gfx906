// src/kernels/cuda/qsa_pattn.cu - see include/strata/kernels/qsa_pattn.hpp.
//
// The default variant uses the same operands and operation order as the decode reference:
//   - score of (cell, head): each lane l's partial k8[0] * q[8l] + ... + k8[7] * q[8l + 7] with k8[e] = (float) code * sc,
//     the 32 partials summed in warp_sum's pairs (reduce12's tree), times `scale`;
//   - chunk softmax: m = warp_max over fmaxf(s[lane], s[lane + 32]); e = __expf(s - m) (0 for a masked or absent cell);
//     l = warp_sum(e[lane] + e[lane + 32]);
//   - chunk value: acc[h] = fmaf(e[c][h], v, acc[h]) over the chunk's cells in ascending order, masked cells skipped,
//     v = (float) code * sc;
//   - merge (attn_merge_kernel): M = fmaxf over the chunks' m; for each chunk in order with m != -FLT_MAX:
//     w = __expf(m - M), L = fmaf(l, w, L), acc = fmaf(acc_c, w, acc); out = L > 0 ? acc / L : 0.
// qsa_pattn_parity compares the outputs with qsa_decode_attn_batch's byte for byte on synthetic selections.
// gfx906's optional packed score and wave-parallel value paths use the same masking and softmax, but are not bitwise.
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/geometry.hpp"
#include "s26_tsum.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if (!defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)) || defined(STRATA_HIP_GFX906)
#define STRATA_PATTN_BUILT 1   // CUDA STRATA_EXPERIMENTAL_SM60 and AMD MI50/MI60 STRATA_HIP_GFX906 builds
#include <cuda_fp16.h>
#else
#define STRATA_PATTN_BUILT 0
#endif

namespace strata::kernels {

// STRATA_PATTN_SM60=1 or STRATA_PATTN_GFX906=1 turns it on (opt-in, read once).
int pattn_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_PATTN_GFX906");
        if (v == nullptr || *v == '\0') v = std::getenv("STRATA_PATTN_SM60");
        const int x = v != nullptr && *v != '\0' ? std::atoi(v) : 0;
        if (x == 0) return 0;
#if STRATA_PATTN_BUILT
#if defined(STRATA_HIP_GFX906)
        std::fprintf(stderr, "strata pattn: gfx906 opt-in (%d): QSA prompt attention on score/value kernels "
                             "(int8 K/V)\n", x);
#else
        std::fprintf(stderr, "strata pattn: STRATA_PATTN_SM60=%d: the prompt path's QSA attention on the sm_6x score / "
                             "value kernels (bit for bit qsa_decode_attn_batch; int8 K/V)\n", x);
#endif
        return 1;
#else
        std::fprintf(stderr, "strata pattn: STRATA_PATTN_SM60 / STRATA_PATTN_GFX906 is set, but this build has no "
                             "score/value kernels; the usual attention runs\n");
        return 0;
#endif
    }();
    return m;
}

#if STRATA_PATTN_BUILT
namespace {

constexpr int HD = 256;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
static_assert(HD == strata::core::kCompiledGeometry.head_dim &&
              G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv &&
              (G == 12 || G == 8),
              "qsa_pattn is compiled for core/geometry.hpp (G=12 or G=8)");
constexpr int CHUNK = 64;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NSC = HD / KV_Q8_GROUP;   // scales per row (4)

__device__ __forceinline__ float warp_sum_x(float v) {
    v += s26ts::xmov<16>(v); v += s26ts::xmov<8>(v);
    v += s26ts::xmov<4>(v); v += s26ts::xmov<2>(v);
    v += s26ts::xmov<1>(v);
    return v;
}
__device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, s26ts::xmov<16>(v)); v = fmaxf(v, s26ts::xmov<8>(v));
    v = fmaxf(v, s26ts::xmov<4>(v)); v = fmaxf(v, s26ts::xmov<2>(v));
    v = fmaxf(v, s26ts::xmov<1>(v));
    return v;
}

// pool row of cell `c0 + t` of query selection `ids` (attn_chunk_kernel_pre75's srow), -1 masked / absent
__device__ __forceinline__ long long cell_row(const QsaAttnPools& p, const int32_t* __restrict__ ids, int c0, int t,
                                              int n_here, int n_kv_heads, int kvh, int page_size) {
    long long r = -1;
    if (t < n_here) {
        const int cell = __ldg(ids + c0 + t);
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    }
    return r;
}

// the chunk's K codes (16-byte loads) and scales (as float) into shared memory; masked / absent cells read row 0
__device__ __forceinline__ void stage_rows(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                           const long long* srow, int n_here, int t, int8_t (*sk)[HD],
                                           float (*sks)[NSC]) {
    uint4 kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = t + THREADS * j, c = idx >> 4, part = idx & 15;
        const long long row = srow[c];
        const long long rr = (c < n_here && row >= 0) ? row : 0;
        kv[j] = __ldg(reinterpret_cast<const uint4*>(codes + rr * HD) + part);
    }
    float sc;
    {
        const int c = t >> 2, g = t & 3;
        const long long row = srow[c];
        const long long rr = (c < n_here && row >= 0) ? row : 0;
        sc = __half2float(__ushort_as_half(__ldg(scales + rr * NSC + g)));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<uint4*>(&sk[0][0])[t + THREADS * j] = kv[j];
    sks[t >> 2][t & 3] = sc;
}

constexpr int PS_BLK = G * CHUNK + 2 * CHUNK + 2 * G;   // floats per (query, KV head, chunk): e, rows (int64), m, l
constexpr int NCM = 33;   // chunks the value kernel keeps (cap <= 2112)

// ---------------------------------------------------------------------------------------------------------------------
// ps_score_x_kernel: the score phase two cells at a time with a select-free reduce-scatter.  reduce12's selects exist
// because the two lanes of an exchange send different slots; here every lane keeps the same slots and sends the same
// slots, and the lane-dependent part is moved into which query head each register slot holds (q is loaded once, so the
// permutation costs nothing per cell) and which of the two cells is "first":
//   slot i (0..11) of lane L holds head P_L(i) = 6 ((i / 6) ^ b3) + ((i % 6 + 3 b2) % 6)       (b_k: bit k of L)
//   first = cell B if b4 else cell A, second = the other one; part1[i] / part2[i] = lane partials of (first / second,
//   head P_L(i)) - the same expression as attn_chunk_kernel_pre75.
//   level 16: r[i]  = part1[i] + shfl(part2[i], 16)   (partner: b4 flipped, so its second is my first, same P)
//   level 8 : r6[i] = r[i] + shfl(r[i + 6], 8)         (P_{L^8}(i) = P_L(i + 6))
//   level 4 : r3[i] = r6[i] + shfl(r6[i + 3], 4)       (P_{L^4}(i) = P_L(i + 3), i < 3)
//   level 2 / 1: reduce24's (heads 6 b3 + 3 b2 + {0, 1, 2}; o0 head +2 b1, o1 head +1 where b1 = 0)
// At every level the value at lane L is its partial at L plus its partial at L ^ o, the same operands warp_sum adds,
// so every score is reduce12's bit for bit.  A pair with an absent / masked cell runs the same code on row 0's staged
// codes and that cell's outputs are not stored (it gets -FLT_MAX).  25 shuffles, 25 adds and 4 selects per pair
// instead of 2 x (15 + 15 + ~30).
__device__ __forceinline__ int px_head(int i, int lane) {
    if constexpr (G == 8) {
        return i ^ ((lane >> 1) & 7);
    } else {
        const int b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
        return 6 * ((i / 6) ^ b3) + ((i % 6 + 3 * b2) % 6);
    }
}
__device__ __forceinline__ void dequant8(const int8_t* krow, float sc, int lane, float (&k8)[8]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(krow + lane * 8);
    const int8_t* cb = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int e = 0; e < 8; ++e) k8[e] = (float) cb[e] * sc;
}
__device__ __forceinline__ float dot8(const float (&k8)[8], const float4& qa, const float4& qb) {
    return k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w + k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z +
           k8[7] * qb.w;
}
template <bool Fast>
struct QPack { float4 lo, hi; };

#if defined(STRATA_HIP_GFX906)
template <> struct QPack<true> { __half2 v[4]; };

// Query packing is shared by all chunks of a query, not repeated in every CTA.
__global__ void __launch_bounds__(256) ps_pack_query_kernel(const float* __restrict__ q, QPack<true>* __restrict__ p,
                                                            size_t count) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto* q4 = reinterpret_cast<const float4*>(q) + i * 2;
    const float4 lo = q4[0], hi = q4[1];
    p[i] = {{__floats2half2_rn(lo.x, lo.y), __floats2half2_rn(lo.z, lo.w),
             __floats2half2_rn(hi.x, hi.y), __floats2half2_rn(hi.z, hi.w)}};
}
#endif

template <bool Fast>
struct ScoreRow {
    float k8[8];
    __device__ __forceinline__ ScoreRow(const int8_t* k, float sc, int lane) { dequant8(k, sc, lane, k8); }
    __device__ __forceinline__ float eval(const QPack<Fast>& q) const { return dot8(k8, q.lo, q.hi); }
};
#if defined(STRATA_HIP_GFX906)
template <> struct ScoreRow<true> {
    __half2 v[4];
    float scale;
    __device__ __forceinline__ ScoreRow(const int8_t* k, float sc, int lane) : scale(sc) {
        const uint2 raw = *reinterpret_cast<const uint2*>(k + lane * 8);
        // Binary16 has unit spacing at 1024. Bias the signed bytes into its
        // mantissa, then subtract 1152 in packed arithmetic (exact for int8).
        constexpr uint32_t hi = 0x64646464u, sign = 0x00800080u;
        const __half2 bias = __float2half2_rn(1152.0f);
        v[0] = __hsub2(__builtin_bit_cast(__half2, __byte_perm(raw.x, hi, 0x5140) ^ sign), bias);
        v[1] = __hsub2(__builtin_bit_cast(__half2, __byte_perm(raw.x, hi, 0x7362) ^ sign), bias);
        v[2] = __hsub2(__builtin_bit_cast(__half2, __byte_perm(raw.y, hi, 0x5140) ^ sign), bias);
        v[3] = __hsub2(__builtin_bit_cast(__half2, __byte_perm(raw.y, hi, 0x7362) ^ sign), bias);
    }
    __device__ __forceinline__ float eval(const QPack<true>& q) const {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc = strata_fdot2_h2(v[j], q.v[j], acc);
        return acc * scale;
    }
};

#endif

template <int UNR, bool Fast>
__device__ __forceinline__ void score_chunk_x(const QPack<Fast> (&queries)[G], const int8_t (*sk)[HD],
                                              const float (*sks)[NSC], const long long* srow, float (*sp)[CHUNK],
                                              int n_here, float scale, int warp, int lane) {
    const bool h16 = (lane & 16) != 0, h2 = (lane & 2) != 0, even = (lane & 1) == 0;
    const int hb = 6 * ((lane >> 3) & 1) + 3 * ((lane >> 2) & 1);
    const int h0 = (G == 8) ? ((lane >> 1) & 7) : (hb + (h2 ? 2 : 0));
    const int h1 = hb + 1;
#pragma unroll UNR
    for (int i = 0; i < CHUNK / WARPS; i += 2) {
        const int ca = warp + WARPS * i, cb = warp + WARPS * (i + 1);
        const bool va = ca < n_here && srow[ca] >= 0, vb = cb < n_here && srow[cb] >= 0;
        if (!va && !vb) {
            if (lane < G) { sp[lane][ca] = -FLT_MAX; sp[lane][cb] = -FLT_MAX; }
            continue;
        }
        const int c1 = h16 ? cb : ca, c2 = h16 ? ca : cb;   // first / second (the staged rows of absent cells are row 0's)
        float r[G];
        {
            float p2[G];
            {
                const ScoreRow<Fast> k2(sk[c2], sks[c2][lane >> 3], lane);
#pragma unroll
                for (int s = 0; s < G; ++s) p2[s] = k2.eval(queries[s]);
            }
            const ScoreRow<Fast> k1(sk[c1], sks[c1][lane >> 3], lane);
#pragma unroll
            for (int s = 0; s < G; ++s) r[s] = k1.eval(queries[s]) + s26ts::xmov<16>(p2[s]);
        }
        const bool vmine = h16 ? vb : va;
        if constexpr (G == 8) {
            float r4[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) r4[s] = r[s] + s26ts::xmov<8>(r[s + 4]);
            float r2[2];
#pragma unroll
            for (int s = 0; s < 2; ++s) r2[s] = r4[s] + s26ts::xmov<4>(r4[s + 2]);
            const float r1 = r2[0] + s26ts::xmov<2>(r2[1]);
            const float o0 = r1 + s26ts::xmov<1>(r1);
            if (even && vmine) sp[h0][c1] = o0 * scale;
        } else {
            float r6[6];
#pragma unroll
            for (int s = 0; s < 6; ++s) r6[s] = r[s] + s26ts::xmov<8>(r[s + 6]);
            float r3[3];
#pragma unroll
            for (int s = 0; s < 3; ++s) r3[s] = r6[s] + s26ts::xmov<4>(r6[s + 3]);
            const float x0 = (h2 ? r3[2] : r3[0]) + s26ts::xmov<2>(h2 ? r3[0] : r3[2]);
            const float x1 = r3[1] + s26ts::xmov<2>(r3[1]);
            const float o0 = x0 + s26ts::xmov<1>(x0);
            const float o1 = x1 + s26ts::xmov<1>(x1);
            if (even && vmine) {
                sp[h0][c1] = o0 * scale;
                if (!h2) sp[h1][c1] = o1 * scale;
            }
        }
        if (lane < G) {
            if (!va) sp[lane][ca] = -FLT_MAX;
            if (!vb) sp[lane][cb] = -FLT_MAX;
        }
    }
}

// ps_score_kernel with score_chunk_x (q loaded in the permuted slot order)
template <int UNR, bool Fast = false>
__global__ void __launch_bounds__(THREADS, 2) ps_score_x_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                const int32_t* __restrict__ ids,
                                                                const int32_t* __restrict__ step, int n_kv_heads,
                                                                int page_size, float scale, float* __restrict__ blocks,
                                                                int n_chunks, int cap,
                                                                const QPack<Fast>* __restrict__ packed = nullptr) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    float* const blk = blocks + (((size_t) blockIdx.z * n_kv_heads + kvh) * n_chunks + chunk) * PS_BLK;
    __shared__ __align__(16) int8_t sk[CHUNK][HD];
    __shared__ __align__(16) float sks[CHUNK][NSC];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) { blk[G * CHUNK + 2 * CHUNK + t] = -FLT_MAX; blk[G * CHUNK + 2 * CHUNK + G + t] = 0.0f; }
        return;
    }
    if (t < CHUNK) {
        const long long r = cell_row(p, ids, c0, t, n_here, n_kv_heads, kvh, page_size);
        srow[t] = r;
        reinterpret_cast<long long*>(blk + G * CHUNK)[t] = r;
    }
    QPack<Fast> queries[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qhead = kvh * G + px_head(h, lane);
        if constexpr (Fast) {
            queries[h] = packed[((size_t) blockIdx.z * n_kv_heads * G + qhead) * (HD / 8) + lane];
        } else {
            const auto* p4 = reinterpret_cast<const float4*>(q + (size_t) qhead * HD + lane * 8);
            queries[h] = {__ldg(p4), __ldg(p4 + 1)};
        }
    }
    __syncthreads();
    stage_rows(p.k_q, p.k_scale, srow, n_here, t, sk, sks);
    __syncthreads();
    score_chunk_x<UNR>(queries, sk, sks, srow, sp, n_here, scale, warp, lane);
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        blk[h * CHUNK + lane] = ea;
        blk[h * CHUNK + lane + 32] = eb;
        const float l = warp_sum_x(ea + eb);
        if (lane == 0) { blk[G * CHUNK + 2 * CHUNK + h] = m; blk[G * CHUNK + 2 * CHUNK + G + h] = l; }
    }
}

// ps_value_d4_kernel: the value kernel with four dims a thread (64 threads, one CTA per (KV head, query)): a cell's four
// codes are one 32-bit load (a warp reads 128 contiguous bytes), its 12 weights three broadcast float4 reads for 48
// fmaf.  V loads run four cells ahead.  Per (dim, head) the fold and the merge are ps_value_kernel's.
__global__ void __launch_bounds__(64) ps_value_d4_kernel(QsaAttnPools p, const int32_t* __restrict__ steps,
                                                         const float* __restrict__ blocks, int n_kv_heads, int n_chunks,
                                                         float* __restrict__ attn) {
    constexpr int NT = 64;
    const int kvh = blockIdx.x, z = blockIdx.y;
    const int t = threadIdx.x;
    const float* const blk0 = blocks + ((size_t) z * n_kv_heads + kvh) * n_chunks * PS_BLK;
    __shared__ float sm_m[NCM][G], sm_w[NCM][G], sm_l[NCM][G];
    __shared__ float sL[G];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ int s_masked;
    const int width = __ldg(steps + (size_t) z * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    for (int i = t; i < n_act * G; i += NT) {
        const int c = i / G, h = i % G;
        sm_m[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + h);
        sm_l[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + G + h);
    }
    __syncthreads();
    if (t < G) {
        float M = -FLT_MAX;
        for (int c = 0; c < n_act; ++c) M = fmaxf(M, sm_m[c][t]);
        float L = 0.0f;
        for (int c = 0; c < n_act; ++c) {
            const float m = sm_m[c][t];
            const float w = __expf(m - M);
            sm_w[c][t] = w;
            const float L_next = fmaf(sm_l[c][t], w, L);
            L = (m == -FLT_MAX) ? L : L_next;
        }
        sL[t] = L;
    }
    const int d0 = 4 * t, g = d0 / KV_Q8_GROUP;
    float acc[4][G];
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d][h] = 0.0f;
    for (int c = 0; c < n_act; ++c) {
        const float* blk = blk0 + (size_t) c * PS_BLK;
        const int n_here = min(CHUNK, width - c * CHUNK);
        __syncthreads();
        if (t == 0) s_masked = 0;
        __syncthreads();
        {
            const long long r = __ldg(reinterpret_cast<const long long*>(blk + G * CHUNK) + t);
            srow[t] = r;
            if (t < n_here && r < 0) s_masked = 1;
        }
#pragma unroll
        for (int j = 0; j < G * CHUNK / NT; ++j) {
            const int idx = t + NT * j, h = idx / CHUNK, cell = idx % CHUNK;
            spt[cell][h] = __ldg(blk + idx);
        }
        __syncthreads();
        float a[4][G];
#pragma unroll
        for (int h = 0; h < G; ++h)
#pragma unroll
            for (int d = 0; d < 4; ++d) a[d][h] = 0.0f;
        const auto fold4 = [&](int cl, uint32_t codes, float sc) {
            const float v0 = (float) (int8_t) (codes & 0xFF) * sc, v1 = (float) (int8_t) ((codes >> 8) & 0xFF) * sc;
            const float v2 = (float) (int8_t) ((codes >> 16) & 0xFF) * sc, v3 = (float) (int8_t) (codes >> 24) * sc;
            float ww[G];
            if constexpr (G == 12) {   // Flash-Next: the three float4 loads this kernel has always had
                const float4* w4 = reinterpret_cast<const float4*>(spt[cl]);
                const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
                const float t12[12] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z, w2.w};
#pragma unroll
                for (int h = 0; h < 12; ++h) ww[h] = t12[h];
            } else if constexpr (G == 8) {  // q4_lite (G = 8): two coalesced float4 loads (MI50 / gfx906 & CUDA)
                const float4* w4 = reinterpret_cast<const float4*>(spt[cl]);
                const float4 w0 = w4[0], w1 = w4[1];
                const float t8[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int h = 0; h < 8; ++h) ww[h] = t8[h];
            } else {                    // other widths: plain loads, any G
#pragma unroll
                for (int h = 0; h < G; ++h) ww[h] = spt[cl][h];
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                a[0][h] = fmaf(ww[h], v0, a[0][h]);
                a[1][h] = fmaf(ww[h], v1, a[1][h]);
                a[2][h] = fmaf(ww[h], v2, a[2][h]);
                a[3][h] = fmaf(ww[h], v3, a[3][h]);
            }
        };
        const auto vld = [&](int cl, uint32_t& codes, float& sc) {
            const long long r = srow[cl];
            const long long rr = r >= 0 ? r : 0;
            codes = __ldg(reinterpret_cast<const uint32_t*>(p.v_q + rr * HD + d0));
            sc = __half2float(__ushort_as_half(__ldg(p.v_scale + rr * NSC + g)));
        };
        if (!s_masked) {
            int cl = 0;
            for (; cl + 4 <= n_here; cl += 4) {
                uint32_t k0, k1, k2, k3;
                float s0, s1, s2, s3;
                vld(cl, k0, s0); vld(cl + 1, k1, s1); vld(cl + 2, k2, s2); vld(cl + 3, k3, s3);
                fold4(cl, k0, s0);
                fold4(cl + 1, k1, s1);
                fold4(cl + 2, k2, s2);
                fold4(cl + 3, k3, s3);
            }
            for (; cl < n_here; ++cl) {
                uint32_t k0;
                float s0;
                vld(cl, k0, s0);
                fold4(cl, k0, s0);
            }
        } else {
            for (int cl = 0; cl < n_here; ++cl) {
                if (srow[cl] < 0) continue;
                uint32_t k0;
                float s0;
                vld(cl, k0, s0);
                fold4(cl, k0, s0);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const bool live = !(sm_m[c][h] == -FLT_MAX);
            const float w = sm_w[c][h];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const float acc_next = fmaf(a[d][h], w, acc[d][h]);
                acc[d][h] = live ? acc_next : acc[d][h];
            }
        }
    }
    __syncthreads();
    float* out = attn + ((size_t) z * n_kv_heads + kvh) * G * HD;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float L = sL[h];
        *reinterpret_cast<float4*>(out + (size_t) h * HD + d0) =
            make_float4(L > 0.0f ? acc[0][h] / L : 0.0f, L > 0.0f ? acc[1][h] / L : 0.0f,
                        L > 0.0f ? acc[2][h] / L : 0.0f, L > 0.0f ? acc[3][h] / L : 0.0f);
    }
}

#if defined(STRATA_HIP_GFX906)
// A wave owns a subset of the chunks and folds against the same global softmax
// maximum. Workgroups process four chunks concurrently and reduce their PV sums once.
__global__ void __launch_bounds__(256, 2) ps_value_waves_kernel(QsaAttnPools p, const int32_t* __restrict__ steps,
                                                               const float* __restrict__ blocks, int n_kv_heads,
                                                               int n_chunks, float* __restrict__ attn) {
    constexpr int NW = 4;
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, d0 = 4 * lane, g = d0 / KV_Q8_GROUP;
    const int kvh = blockIdx.x, z = blockIdx.y;
    const float* const blk0 = blocks + ((size_t) z * n_kv_heads + kvh) * n_chunks * PS_BLK;
    __shared__ float maxima[NCM][G], totals[NCM][G], rescale[NCM][G], denom[G];
    __shared__ long long rows[NW][CHUNK];
    union Work {
        __half2 weights2[NW][CHUNK / 2][G];
        float4 fold[NW][2][64];
    };
    __shared__ __align__(16) Work work;
    const int width = __ldg(steps + (size_t) z * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    for (int i = tid; i < n_act * G; i += 256) {
        const int c = i / G, h = i % G;
        const float* ml = blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + h;
        maxima[c][h] = __ldg(ml);
        totals[c][h] = __ldg(ml + G);
    }
    __syncthreads();
    if (tid < G) {
        float M = -FLT_MAX, L = 0.0f;
        for (int c = 0; c < n_act; ++c) M = fmaxf(M, maxima[c][tid]);
        for (int c = 0; c < n_act; ++c) {
            const float m = maxima[c][tid];
            const float w = m == -FLT_MAX ? 0.0f : __expf(m - M);
            rescale[c][tid] = w;
            L = fmaf(totals[c][tid], w, L);
        }
        denom[tid] = L;
    }
    __syncthreads();
    float acc[G][4] = {};
    for (int c = wave; c < n_act; c += NW) {
        const float* const blk = blk0 + (size_t) c * PS_BLK;
        const int n_here = min(CHUNK, width - c * CHUNK);
        rows[wave][lane] = __ldg(reinterpret_cast<const long long*>(blk + G * CHUNK) + lane);
        for (int i = lane; i < (CHUNK / 2) * G; i += 64) {
            const int h = i / (CHUNK / 2), pair = i % (CHUNK / 2);
            const float2 e = __ldg(reinterpret_cast<const float2*>(blk + h * CHUNK) + pair);
            const float w = rescale[c][h];
            work.weights2[wave][pair][h] = __floats2half2_rn(e.x * w, e.y * w);
        }
        __syncwarp();
        const auto load = [&](int cl, uint32_t& codes, float& scale) {
            const long long row = rows[wave][cl];
            const long long r = row < 0 ? 0 : row;
            codes = __ldg(reinterpret_cast<const uint32_t*>(p.v_q + r * HD + d0));
            scale = row < 0 ? 0.0f : __half2float(__ushort_as_half(__ldg(p.v_scale + r * NSC + g)));
        };
        // Pair one dimension of two cells, rebias their signed codes into the binary16 mantissa,
        // and reuse each dequantized pair across all query heads.
        const auto pair = [&](int cl, uint32_t va, uint32_t vb, float sa, float sb) {
            __half2 data[4];
            const __half2 sc = __floats2half2_rn(sa, sb);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const uint32_t bits = __builtin_amdgcn_perm(vb, va, 0x0c040c00u + 0x00010001u * d) ^ 0x64806480u;
                data[d] = __hmul2(__hsub2(__builtin_bit_cast(__half2, bits), __float2half2_rn(1152.0f)), sc);
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const __half2 w = work.weights2[wave][cl / 2][h];
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[h][d] = strata_fdot2_h2(w, data[d], acc[h][d]);
            }
        };
        for (int cl = 0; cl < n_here; cl += 4) {
            uint32_t v[4]; float sc[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) load(cl + i, v[i], sc[i]);
            pair(cl, v[0], v[1], sc[0], sc[1]);
            pair(cl + 2, v[2], v[3], sc[2], sc[3]);
        }
        __syncwarp();
    }
    __syncthreads();
    float* out = attn + ((size_t) z * n_kv_heads + kvh) * G * HD;
#pragma unroll
    for (int h = 0; h < G; h += 2) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
            work.fold[wave][i][lane] = make_float4(acc[h + i][0], acc[h + i][1], acc[h + i][2], acc[h + i][3]);
        __syncthreads();
        if (wave == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float inv = denom[h + i] > 0.0f ? __fdividef(1.0f, denom[h + i]) : 0.0f;
                const float4 a = work.fold[0][i][lane], b = work.fold[1][i][lane];
                const float4 c = work.fold[2][i][lane], d = work.fold[3][i][lane];
                *reinterpret_cast<float4*>(out + (size_t) (h + i) * HD + d0) =
                    make_float4(((a.x + b.x) + (c.x + d.x)) * inv, ((a.y + b.y) + (c.y + d.y)) * inv,
                                ((a.z + b.z) + (c.z + d.z)) * inv, ((a.w + b.w) + (c.w + d.w)) * inv);
            }
        }
        __syncthreads();
    }
}
#endif

bool pattn_device_ok() {
#if defined(STRATA_HIP_GFX906)
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        cudaDeviceProp prop{};
        const bool yes = cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                         strata::kernels::gfx_arch_is_gfx906(prop.gcnArchName);
        if (!yes) (void) cudaGetLastError();
        ok[dev] = yes ? 1 : -1;
    }
    return ok[dev] > 0;
#else
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc[dev] == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = major;
    }
    return cc[dev] == 6;
#endif
}

}  // namespace

bool qsa_pattn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                     const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                     void* stream) {
    return pattn_device_ok() && qsa_pattn_batch_any_arch(q, pools, ids, steps, cap, s, scratch, scratch_floats, attn, n_q, stream);
}

bool qsa_pattn_batch_any_arch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                              int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn,
                              int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || qsa_pools_fp8(pools) || pools.k_q == nullptr || pools.v_q == nullptr || pools.k_q4 != nullptr ||
        pools.v_q4 != nullptr || !pools.k_scale || !pools.v_scale)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const float scale = 1.0f / sqrtf((float) HD);
    if (n_chunks > NCM) return false;   // a longer selection keeps the usual path
    // the scratch holds the blocks of one batch of queries (probabilities, rows, m and l of every chunk), evenly split
#if defined(STRATA_HIP_GFX906)
    static const bool fdot2 = [] {
        const char* v = std::getenv("STRATA_PATTN_GFX906_FDOT2");
        return v && std::atoi(v) != 0;
    }();
    const uint64_t packed_q = fdot2 ? (uint64_t) s.n_head * (HD / 8) * (sizeof(QPack<true>) / sizeof(float)) : 0;
#else
    const uint64_t packed_q = 0;
#endif
    const uint64_t block_q = (uint64_t) s.n_head_kv * (uint64_t) n_chunks * PS_BLK;
    const uint64_t per_q = block_q + packed_q;
    const int64_t max_batch = (int64_t) (scratch_floats / per_q);
    if (max_batch < 1) return false;
    const int64_t n_batches = (n_q + max_batch - 1) / max_batch;
    const int64_t batch = (n_q + n_batches - 1) / n_batches;
    for (int64_t t0 = 0; t0 < n_q; t0 += batch) {
        const int64_t nb = n_q - t0 < batch ? n_q - t0 : batch;
        const dim3 g1((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) nb);
        const dim3 g2((unsigned) s.n_head_kv, (unsigned) nb);
        const float* qb = q + (size_t) t0 * s.n_head * HD;
        const int32_t* ib = ids + (size_t) t0 * cap;
        const int32_t* sb = steps + (size_t) t0 * kStepCount;
        float* out = attn + (size_t) t0 * s.n_head * HD;
#if defined(STRATA_HIP_GFX906)
        if (fdot2) {
            auto* packed = reinterpret_cast<QPack<true>*>(scratch + (size_t) nb * block_q);
            const size_t count = (size_t) nb * s.n_head * (HD / 8);
            ps_pack_query_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, st>>>(qb, packed, count);
            ps_score_x_kernel<1, true><<<g1, THREADS, 0, st>>>(qb, pools, ib, sb, (int) s.n_head_kv, (int) s.page_size,
                                                               scale, scratch, n_chunks, (int) cap, packed);
            ps_value_waves_kernel<<<g2, 256, 0, st>>>(pools, sb, scratch, (int) s.n_head_kv, n_chunks, out);
            continue;
        }
#endif
        ps_score_x_kernel<1><<<g1, THREADS, 0, st>>>(qb, pools, ib, sb, (int) s.n_head_kv, (int) s.page_size, scale,
                                                     scratch, n_chunks, (int) cap);
        ps_value_d4_kernel<<<g2, 64, 0, st>>>(pools, sb, scratch, (int) s.n_head_kv, n_chunks, out);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        // a launch that did not start: say so once, and let the caller run the usual attention over the whole chunk
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "strata pattn: launch failed (%s); the usual attention runs instead\n", cudaGetErrorString(e));
        }
        return false;
    }
    return true;
}

#else  // not the experimental sm_60 CUDA build
bool qsa_pattn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                     float*, uint64_t, float*, int64_t, void*) { return false; }
bool qsa_pattn_batch_any_arch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                              float*, uint64_t, float*, int64_t, void*) { return false; }
#endif

}  // namespace strata::kernels
