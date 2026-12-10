#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/core/geometry.hpp"
#include "s26_tsum.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HD = 256;
constexpr int G = 8;
constexpr int THREADS = 256;
constexpr int NSC = HD / KV_Q8_GROUP;
constexpr int MAX_SELECTION = 2112;
static_assert(HD == core::kCompiledGeometry.head_dim &&
              core::kCompiledGeometry.n_head == G * core::kCompiledGeometry.n_head_kv);
static_assert(core::kCompiledGeometry.idx_top_k + core::kCompiledGeometry.idx_block - 1 <= MAX_SELECTION);

// Pool row of a selected cell. A masked or absent cell has row -1.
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
template <int NT, int CELLS>
__device__ __forceinline__ void stage_rows(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                           const long long* srow, int n_here, int t, int8_t (*sk)[HD],
                                           float (*sks)[NSC]) {
    static_assert(NT == CELLS * NSC);
    uint4 kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = t + NT * j, c = idx >> 4, part = idx & 15;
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
    for (int j = 0; j < 4; ++j) reinterpret_cast<uint4*>(&sk[0][0])[t + NT * j] = kv[j];
    sks[t >> 2][t & 3] = sc;
}

// Reuse each K pair for the eight heads. Permuted query slots let the two
// logical warps reduce-scatter without choosing a different slot at each lane.
struct PackedQuery { __half2 v[4]; };

struct ScoreRow {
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
    __device__ __forceinline__ float eval(const PackedQuery& q) const {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc = strata_fdot2_h2(v[j], q.v[j], acc);
        return acc * scale;
    }
};


template <int UNR, int NT, int CELLS>
__device__ __forceinline__ void score_chunk_x(const PackedQuery (&queries)[G], const int8_t (*sk)[HD],
                                              const float (*sks)[NSC], const long long* srow, float (*sp)[CELLS],
                                              int n_here, float scale, int warp, int lane) {
    const bool h16 = (lane & 16) != 0, even = (lane & 1) == 0;
    const int h0 = (lane >> 1) & 7;
#pragma unroll UNR
    for (int i = 0; i < CELLS / (NT / 32); i += 2) {
        const int ca = warp + (NT / 32) * i, cb = warp + (NT / 32) * (i + 1);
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
                const ScoreRow k2(sk[c2], sks[c2][lane >> 3], lane);
#pragma unroll
                for (int s = 0; s < G; ++s) p2[s] = k2.eval(queries[s]);
            }
            const ScoreRow k1(sk[c1], sks[c1][lane >> 3], lane);
#pragma unroll
            for (int s = 0; s < G; ++s) r[s] = k1.eval(queries[s]) + s26ts::xmov<16>(p2[s]);
        }
        const bool vmine = h16 ? vb : va;
        float r4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) r4[s] = r[s] + s26ts::xmov<8>(r[s + 4]);
        float r2[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) r2[s] = r4[s] + s26ts::xmov<4>(r4[s + 2]);
        const float r1 = r2[0] + s26ts::xmov<2>(r2[1]);
        const float o0 = r1 + s26ts::xmov<1>(r1);
        if (even && vmine) sp[h0][c1] = o0 * scale;
        if (lane < G) {
            if (!va) sp[lane][ca] = -FLT_MAX;
            if (!vb) sp[lane][cb] = -FLT_MAX;
        }
    }
}

// Four physical waves each stream every fourth 16-cell tile. Within a wave,
// two logical warps score the tile; eight lanes per head then reduce its softmax.
// There is no cross-wave synchronization until the final FP32 state merge.
constexpr int ONLINE_TILE = 16;
constexpr int ONLINE_WAVE = 64;
constexpr int ONLINE_WAVES = THREADS / ONLINE_WAVE;

struct OnlineTile {
    alignas(16) int8_t k[ONLINE_TILE][HD];
    float ks[ONLINE_TILE][NSC];
    long long row[ONLINE_TILE];
    float score[G][ONLINE_TILE];
    __half2 weight[ONLINE_TILE / 2][G];
    float old_weight[G];
};

__global__ void __launch_bounds__(THREADS, 2) ps_online_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                               const int32_t* __restrict__ ids,
                                                               const int32_t* __restrict__ steps, int n_kv_heads,
                                                               int page_size, int cap, float* __restrict__ out) {
    const int kvh = blockIdx.x, tid = threadIdx.x, wave = tid / ONLINE_WAVE, lane = tid % ONLINE_WAVE;
    const size_t z = blockIdx.y;
    const size_t q0 = (z * n_kv_heads + kvh) * G * HD;
    ids += z * cap;
    const int width = min(cap, __ldg(steps + z * kStepCount + kStepWidth));
    const int d0 = 4 * lane;
    const int sm_head = lane / (ONLINE_TILE / 2), sm_pair = lane % (ONLINE_TILE / 2);
    union Work {
        OnlineTile tile[ONLINE_WAVES];
        float4 fold[ONLINE_WAVES][G / 2][ONLINE_WAVE];
    };
    __shared__ Work work;
    __shared__ float maxima[ONLINE_WAVES][G], totals[ONLINE_WAVES][G];
    auto& tile = work.tile[wave];
    float m = -FLT_MAX, l = 0.0f;
    float acc[G][4] = {};
    PackedQuery queries[G];
    const int lane32 = lane & 31;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const auto* p4 = reinterpret_cast<const float4*>(q + q0 + (h ^ ((lane32 >> 1) & 7)) * HD + lane32 * 8);
        const float4 a = __ldg(p4), b = __ldg(p4 + 1);
        queries[h] = {{__floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w),
                       __floats2half2_rn(b.x, b.y), __floats2half2_rn(b.z, b.w)}};
    }
    for (int c0 = wave * ONLINE_TILE; c0 < width; c0 += ONLINE_WAVES * ONLINE_TILE) {
        const int n_here = min(ONLINE_TILE, width - c0);
        if (lane < ONLINE_TILE) tile.row[lane] = cell_row(p, ids, c0, lane, n_here, n_kv_heads, kvh, page_size);
        __syncwarp();
        stage_rows<ONLINE_WAVE, ONLINE_TILE>(p.k_q, p.k_scale, tile.row, n_here, lane, tile.k, tile.ks);
        __syncwarp();
        score_chunk_x<1, ONLINE_WAVE, ONLINE_TILE>(queries, tile.k, tile.ks, tile.row, tile.score,
                                                  n_here, 1.0f / 16.0f, lane / 32, lane32);
        __syncwarp();
        const int c = 2 * sm_pair;
        const float a = tile.score[sm_head][c], b = tile.score[sm_head][c + 1];
        float top = fmaxf(a, b);
        top = fmaxf(top, s26ts::xmov<4>(top));
        top = fmaxf(top, s26ts::xmov<2>(top));
        top = fmaxf(top, s26ts::xmov<1>(top));
        const float next = fmaxf(m, top);
        const float old = next == m ? 1.0f : __expf(m - next);
        const float ea = tile.row[c] < 0 ? 0.0f : __expf(a - next);
        const float eb = tile.row[c + 1] < 0 ? 0.0f : __expf(b - next);
        float add = ea + eb;
        add += s26ts::xmov<4>(add);
        add += s26ts::xmov<2>(add);
        add += s26ts::xmov<1>(add);
        l = fmaf(l, old, add);
        m = next;
        tile.weight[sm_pair][sm_head] = __floats2half2_rn(ea, eb);
        if (sm_pair == 0) tile.old_weight[sm_head] = old;
        __syncwarp();
        // One 32-bit V load per lane, reused for all eight heads. Round the
        // values and probabilities to FP16 for dot2, not the accumulators.
        const auto load = [&](int cl, uint32_t& code, __half& scale) {
            long long r = tile.row[cl];
            // cl and its row are the same for the full physical wave.
            // Keep the two prefetched row bases out of the vector file.
            const auto bits = static_cast<uint64_t>(r);
            const auto lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits));
            const auto hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits >> 32));
            r = __builtin_bit_cast(int64_t, (uint64_t(hi) << 32) | lo);
            const bool live = r >= 0;
            // Use row 0 for absent cells, as for K staging. Mask both
            // operands to produce positive-zero padding.
            const long long mapped = live ? r : 0;
            const uint32_t mask = 0u - static_cast<uint32_t>(live);
            code = __ldg(reinterpret_cast<const uint32_t*>(p.v_q + mapped * HD + d0)) & mask;
            const auto sc = __ldg(p.v_scale + mapped * NSC + d0 / KV_Q8_GROUP);
            scale = __ushort_as_half(static_cast<uint16_t>(sc & mask));
        };
        const auto pair = [&](int cl, uint32_t va, uint32_t vb, __half sa, __half sb) {
            __half2 v[4];
            const __half2 scale = __halves2half2(sa, sb);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const uint32_t bits = __builtin_amdgcn_perm(vb, va, 0x0c040c00u + 0x00010001u * d) ^ 0x64806480u;
                v[d] = __hmul2(__hsub2(__builtin_bit_cast(__half2, bits), __float2half2_rn(1152.0f)), scale);
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const __half2 w = tile.weight[cl / 2][h];
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[h][d] = strata_fdot2_h2(w, v[d], acc[h][d]);
            }
        };
        struct ValuePair { uint32_t a, b; __half sa, sb; };
        const auto fetch = [&](int cl) {
            ValuePair v;
            load(cl, v.a, v.sa);
            load(cl + 1, v.b, v.sb);
            return v;
        };
        // Each group's lanes hold the same old factor. When no head needs
        // rescaling, avoid all eight LDS reads and their 32 multiplies.
        if (__any(old != 1.0f)) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float w = tile.old_weight[h];
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[h][d] *= w;
            }
        }
        for (int cl = 0; cl < n_here; cl += 4) {
            const ValuePair a = fetch(cl);
            // Keep the same fold order; the second pair's loads can run
            // while the first pair consumes the dot2 pipeline.
            const ValuePair b = fetch(cl + 2);
            // Without this compiler barrier LLVM sinks the second load
            // group below the first fold. It emits no wave barrier.
            asm volatile("" ::: "memory");
            pair(cl, a.a, a.b, a.sa, a.sb);
            if (cl + 2 < n_here) pair(cl + 2, b.a, b.b, b.sa, b.sb);
        }
        __syncwarp();
    }
    if (sm_pair == 0) {
        maxima[wave][sm_head] = m;
        totals[wave][sm_head] = l;
    }
    __syncthreads();
    // Reuse LDS for two passes over the wave partials. Each output wave
    // handles one head in each pass for G=8.
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
        for (int h = 0; h < G / 2; ++h) {
            const auto& v = acc[pass * (G / 2) + h];
            work.fold[wave][h][lane] = make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();
        for (int h = wave; h < G / 2; h += ONLINE_WAVES) {
            const int head = pass * (G / 2) + h;
            float top = -FLT_MAX, denom = 0.0f;
#pragma unroll
            for (int w = 0; w < ONLINE_WAVES; ++w) top = fmaxf(top, maxima[w][head]);
            float4 result = {};
#pragma unroll
            for (int w = 0; w < ONLINE_WAVES; ++w) {
                const float weight = totals[w][head] > 0.0f ? __expf(maxima[w][head] - top) : 0.0f;
                denom = fmaf(weight, totals[w][head], denom);
                const float4 v = work.fold[w][h][lane];
                result.x = fmaf(weight, v.x, result.x);
                result.y = fmaf(weight, v.y, result.y);
                result.z = fmaf(weight, v.z, result.z);
                result.w = fmaf(weight, v.w, result.w);
            }
            const float inv = denom > 0.0f ? __fdividef(1.0f, denom) : 0.0f;
            *reinterpret_cast<float4*>(out + q0 + head * HD + d0) =
                make_float4(result.x * inv, result.y * inv, result.z * inv, result.w * inv);
        }
        if (pass == 0) __syncthreads();
    }
}

}  // namespace

void qsa_pattn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                    int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || s.n_head_kv <= 0 ||
        cap <= 0 || cap > MAX_SELECTION || s.page_size <= 0 || !q || !ids || !steps || !attn || !pools.page_table ||
        qsa_pools_fp8(pools) || !pools.k_q || !pools.v_q || pools.k_q4 || pools.v_q4 ||
        !pools.k_scale || !pools.v_scale)
        throw std::invalid_argument("QSA Prefill requires paged INT8 KV and GQA8 with head dimension 256");
    const cudaStream_t st = (cudaStream_t) stream;
    const size_t cols = s.n_head * HD;
    for (int64_t t0 = 0; t0 < n_q; t0 += 65535) {
        const dim3 grid((unsigned) s.n_head_kv, (unsigned) std::min<int64_t>(65535, n_q - t0));
        ps_online_kernel<<<grid, THREADS, 0, st>>>(q + t0 * cols, pools, ids + t0 * cap, steps + t0 * kStepCount,
                                                  (int) s.n_head_kv, (int) s.page_size, (int) cap, attn + t0 * cols);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
            throw std::runtime_error(std::string("QSA Prefill launch failed: ") + cudaGetErrorString(e));
    }
}

}  // namespace strata::kernels
