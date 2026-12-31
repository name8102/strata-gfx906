#include "strata/kernels/dflash2_layout.hpp"
// src/kernels/cuda/dflash2.cu - the small kernels of the DFlash2 drafter.  See include/strata/kernels/dflash2.hpp.
#include "strata/kernels/dflash2.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/per_device_flag.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HD = kDf2Hd;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// Bit-exact Wave32 register-only butterfly reductions via s26ts::xmov (v_permlanex16_b32 + DPP row_xmask on gfx10+,
// GCN5 DPP + ds_swizzle on gfx906, __shfl_xor_sync on CUDA), eliminating ds_bpermute LDS round-trips across all DFlash2 drafter kernels.
__device__ __forceinline__ float df2_wave_sum(float v) { return s26ts::tplain<16>(v); }

__device__ __forceinline__ float df2_wave_max(float v) {
    v = fmaxf(v, s26ts::xmov<16>(v));
    v = fmaxf(v, s26ts::xmov<8>(v));
    v = fmaxf(v, s26ts::xmov<4>(v));
    v = fmaxf(v, s26ts::xmov<2>(v));
    v = fmaxf(v, s26ts::xmov<1>(v));
    return v;
}

template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) {
    return strata_xor_i32<O>(v);
}

template <int O>
__device__ __forceinline__ void df2_topk_step(float& bv, int& bi) {
    const float ov = s26ts::xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <int O>
__device__ __forceinline__ void df2_topk_step3(float& bv, int& bi, int& bp) {
    const float ov = s26ts::xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    const int op = df2_xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
}

template <int R, typename SegT>
__device__ __forceinline__ void df2_reduce_store_cols(float (&acc)[R][8], int lane, int ncols, const SegT& sg, int row_base) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        float vr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vr[r] = acc[r][c];
        const float sum = s26ts::tsum<R>(vr, lane);
        const int r_out = s26ts::tsum_token<R>(lane);
        if (lane == s26ts::tsum_lane<R>(r_out)) sg.y[(size_t) c * sg.n_out + row_base + r_out] = sum;
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define STRATA_DF2_WMMA_GFX11 1
#else
#define STRATA_DF2_WMMA_GFX11 0
#endif

// ---- the grouped dynamic 2-tap convolution over the block's rows
__global__ void conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                            const float* __restrict__ resid, float* __restrict__ out, int rows, int H, int group) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H, c = i % H;
    const int groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    out[i] = resid ? resid[i] + acc : acc;
}

__global__ void rope_table_kernel(const int32_t* __restrict__ pos, int rows, float theta, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = pow((double) theta, -(double) (2 * i) / (double) HD);
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void rope_inv_kernel(float theta, double* __restrict__ inv) {
    const int i = threadIdx.x;   // 64 threads
    inv[i] = pow((double) theta, -(double) (2 * i) / (double) HD);
}

__global__ void iota_pos_kernel(int32_t* __restrict__ pos, int32_t pos0, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i;
}

__global__ void rope_table_inv_kernel(const int32_t* __restrict__ pos, int rows, const double* __restrict__ inv_tab, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = inv_tab[i];
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

// one block per (row, head), 128 threads: out = rope(rmsnorm(in) * gamma)
__global__ void norm_rope_kernel(const float* __restrict__ in, int in_stride, const float* __restrict__ gamma, const int32_t* __restrict__ pos,
                                 const float* __restrict__ table, float* __restrict__ out, int slot_mod, int heads, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = in[(size_t) r * in_stride + h * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float v = x * rsqrtf(tot / (float) HD + eps) * gamma[d];
    float res = v;
    if (table != nullptr) {
        y[d] = v;
        __syncthreads();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], s = table[(r * 2 + 1) * 64 + i];
        res = d < 64 ? v * c - y[d + 64] * s : v * c + y[d - 64] * s;
    }
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    // a ring (slot_mod > 0) is head-major [head][slot][128], the block's own keys row-major [row][head][128]
    out[slot_mod > 0 ? ((size_t) h * slot_mod + slot) * HD + d : ((size_t) slot * heads + h) * HD + d] = res;
}

__global__ void copy_rows_kernel(const float* __restrict__ in, float* __restrict__ out, const int32_t* __restrict__ pos, int slot_mod, int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int r = i / cols, c = i % cols;
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    out[slot_mod > 0 ? ((size_t) (c / HD) * slot_mod + slot) * HD + c % HD : (size_t) slot * cols + c] = in[i];
}

// ---- attention.  grid (n_kv * (gqa / 4), kDf2MaxChunks), 128 threads.  Each block handles 32 queries (4 heads x 8 rows) of one K/V head;
// S = Q K^T in 4 x 4 register tiles (64 threads), the online softmax per query, O += P V in 4 x 8 register tiles (128 threads).
constexpr int AS = 132;   // smem row stride of the Q / K / V tiles (float4 aligned, conflict-free for the 4 x 4 tiles)
constexpr int PS = 36;    // stride of the transposed probabilities P[key][query]
__device__ __forceinline__ uint32_t df2_half_pair(float lo, float hi) {
    return __builtin_bit_cast(uint32_t, __floats2half2_rn(lo, hi));
}

// Two full wave64s: 2 queries x 4 keys per lane for QK, then 4 queries x 8 dimensions for PV.
// Q/K and P/V use packed FP16 operands; scores, softmax state and both dot accumulators are FP32.
__global__ void __launch_bounds__(128) attn_part_gfx906_kernel(
    const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, float* __restrict__ part,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, int n_kv, int gqa) {
    constexpr int QK = HD / 2 + 1;
    constexpr int VS = HD;
    constexpr int P = 33;
    __shared__ uint32_t qs[32][QK];
    __shared__ union {
        uint32_t k[32][QK];
        uint32_t v[16][VS];
    } kv;
    __shared__ uint32_t ps[16][P];
    __shared__ float corr[32];
    __shared__ bool valid[32];

    const int tid = threadIdx.x, group = blockIdx.x, chunk = blockIdx.y;
    const int qg_per_kv = gqa / 4, kvh = group / qg_per_kv;
    const int n_qgroups = n_kv * qg_per_kv, n_heads = n_kv * gqa;
    const int s = *anchor_pos, lo = max(0, s - (window - 1));
    const int nctx = s - lo, nkeys = nctx + kDf2Rows;
    const int begin = chunk * kDf2Chunk, end = min(begin + kDf2Chunk, nkeys);
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const out = part + (((size_t) chunk * n_qgroups + group) * 32) * 130;
    if (begin >= nkeys) {
        for (int i = tid; i < 32 * 130; i += 128) out[i] = i % 130 == 0 ? -INFINITY : 0.0f;
        return;
    }

    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d = i % (HD / 4) * 4;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) (a / 4) * n_heads + group * 4 + a % 4) * HD + d);
        qs[a][d / 2] = df2_half_pair(v.x * scale, v.y * scale);
        qs[a][d / 2 + 1] = df2_half_pair(v.z * scale, v.w * scale);
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {};
    const int qi0 = tid / 8 * 2, key0 = tid % 8 * 4;
    const int qv0 = tid / 16 * 4, dim0 = tid % 16;
    float o[4][8] = {};
    auto row = [&](int k, const float* ring, const float* blk) -> const float* {
        if (k < nctx) return ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD;
        if (k < nkeys) return blk + ((size_t) (k - nctx) * n_kv + kvh) * HD;
        return nullptr;
    };
    for (int k0 = begin; k0 < end; k0 += 32) {
        __syncthreads();  // previous tile's P/V readers are finished
        for (int i = tid; i < 32 * HD / 4; i += 128) {
            const int t = i / (HD / 4), d = i % (HD / 4) * 4;
            const float* src = row(k0 + t, kring, kblk);
            const float4 v = src ? *reinterpret_cast<const float4*>(src + d) : make_float4(0, 0, 0, 0);
            kv.k[t][d / 2] = df2_half_pair(v.x, v.y);
            kv.k[t][d / 2 + 1] = df2_half_pair(v.z, v.w);
        }
        if (tid < 32) {
            const int k = k0 + tid;
            valid[tid] = tag == nullptr || k >= nctx || tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k));
        }
        __syncthreads();
        float acc[2][4] = {};
#pragma unroll 4
        for (int d = 0; d < HD / 2; ++d) {
            const uint32_t qa = qs[qi0][d], qb = qs[qi0 + 1][d];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t k = kv.k[key0 + j][d];
                acc[0][j] = gfx906::fdot2(qa, k, acc[0][j]);
                acc[1][j] = gfx906::fdot2(qb, k, acc[1][j]);
            }
        }
        // The eight lanes for each query pair normalize their QK scores in registers.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int qi = qi0 + i;
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = key0 + j, k = k0 + t;
                const bool ok = k < nkeys && (k >= nctx || (valid[t] && lo + k > s + qi / 4 - window));
                acc[i][j] = ok ? acc[i][j] : -INFINITY;
                mx = fmaxf(mx, acc[i][j]);
            }
            mx = fmaxf(mx, s26ts::xmov<1>(mx));
            mx = fmaxf(mx, s26ts::xmov<2>(mx));
            mx = fmaxf(mx, s26ts::xmov<4>(mx));
            const float next = fmaxf(m[i], mx);
            const float c = m[i] == -INFINITY ? 0.0f : __expf(m[i] - next);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const float a = acc[i][j] == -INFINITY ? 0.0f : __expf(acc[i][j] - next);
                const float b = acc[i][j + 1] == -INFINITY ? 0.0f : __expf(acc[i][j + 1] - next);
                ps[(key0 + j) / 2][qi] = df2_half_pair(a, b);
                sum += a;
                sum += b;
            }
            sum += s26ts::xmov<1>(sum);
            sum += s26ts::xmov<2>(sum);
            sum += s26ts::xmov<4>(sum);
            l[i] = l[i] * c + sum;
            m[i] = next;
            if (key0 == 0) corr[qi] = c;
        }
        __syncthreads();  // release K storage for the transposed V tile

        for (int i = tid; i < 16 * HD / 4; i += 128) {
            const int t = i / (HD / 4), d = i % (HD / 4) * 4;
            const float* a = row(k0 + 2 * t, vring, vblk);
            const float* b = row(k0 + 2 * t + 1, vring, vblk);
            const float4 av = a ? *reinterpret_cast<const float4*>(a + d) : make_float4(0, 0, 0, 0);
            const float4 bv = b ? *reinterpret_cast<const float4*>(b + d) : make_float4(0, 0, 0, 0);
            kv.v[t][d] = df2_half_pair(av.x, bv.x);
            kv.v[t][d + 1] = df2_half_pair(av.y, bv.y);
            kv.v[t][d + 2] = df2_half_pair(av.z, bv.z);
            kv.v[t][d + 3] = df2_half_pair(av.w, bv.w);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float scale_o = corr[qv0 + i];
#pragma unroll
            for (int d = 0; d < 8; ++d) o[i][d] *= scale_o;
        }
#pragma unroll 4
        for (int t = 0; t < 16; ++t) {
            uint32_t v[8];
#pragma unroll
            for (int d = 0; d < 8; ++d) v[d] = kv.v[t][dim0 + 16 * d];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t p = ps[t][qv0 + i];
#pragma unroll
                for (int d = 0; d < 8; ++d) o[i][d] = gfx906::fdot2(p, v[d], o[i][d]);
            }
        }
    }
    if (key0 == 0) {
        out[qi0 * 130] = m[0]; out[qi0 * 130 + 1] = l[0];
        out[(qi0 + 1) * 130] = m[1]; out[(qi0 + 1) * 130 + 1] = l[1];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* dst = out + (size_t) (qv0 + i) * 130 + 2 + dim0;
#pragma unroll
        for (int d = 0; d < 8; ++d) dst[16 * d] = o[i][d];
    }
}

bool df2_attn_gfx906_enabled() {
    static strata::core::PerDeviceFlag<> gfx906_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    return gfx906_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && gfx_arch_is_gfx906(p.gcnArchName);
    });
}

__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* __restrict__ xq, float* __restrict__ xd);

__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* __restrict__ xq, float* __restrict__ xd);

__global__ void attn_merge_kernel(const float* __restrict__ part, int8_t* __restrict__ xq, float* __restrict__ xd, int n_qgroups) {
    const int a = blockIdx.x;                      // qg_blk * 32 + qi
    const int qg_blk = a >> 5, qi = a & 31, d = threadIdx.x;
    float M = -INFINITY;
    for (int c = 0; c < kDf2MaxChunks; ++c) M = fmaxf(M, part[(((size_t) c * n_qgroups + qg_blk) * 32 + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < kDf2MaxChunks; ++c) {
        const float* p = part + (((size_t) c * n_qgroups + qg_blk) * 32 + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, g = qi & 3;
    const int head = qg_blk * 4 + g;
    const int n_heads = n_qgroups * 4;
    // the output row `row`, head `head`, dims d: quant block head * 4 + d / 32 of the (n_heads * HD)-wide row
    quant_block(L > 0.0f ? o / L : 0.0f, head * (HD / 32) + (d >> 5), row, n_heads * HD, xq, xd);
}

// ---- Q8 GEMM for up to 8 activation columns (the drafter's matrices)
//
// Weights are TILED (df2_q8_tile makes them from GGUF Q8_0 blocks): a group of 8 rows is one unit; per 512 values of the reduction axis (a "step",
// 16 Q8 blocks) the group stores the 8 rows' 512 int8 one after the other (4 KB), so a warp that works on a group reads 4 KB contiguous per step
// (lane = block * 2 + half: one 16-byte load per row).  The fp16 block scales follow all the int8 of the matrix, in the same tile order (8 rows x 16
// blocks = 256 bytes a step).  Activations: x_q (int8 [col][n_in]) and x_d (float [col][n_in / 32]); a column's 512 bytes of a step are contiguous.
struct Df2Seg { const int8_t* q; const __half* d; float* y; int n_out; int row0; };
struct Df2Segs { Df2Seg s[3]; int n; };

// The matrix a warp's rows belong to.  Constant indices only: a loop over segs.s[si] makes the by-value parameter struct live in local memory (STACK 104 in the spill guard).
__device__ __forceinline__ Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

// MI50 (gfx906) cooperative LDS-staged DFlash2 Q4_0 and Q8_0 GEMM kernels:
// Stages each 512-K step of up to 8 columns once per CTA. Q4_0 weights are centered before the
// native signed dot4 so there is no per-column activation sum or post-dot zero-point correction.
// Block sizes are always exact multiples of physical wave64 (128 or 256 threads). Bit-identical to gemm4/gemm8_kernel.
template <int WARPS, int R, bool FULL8>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 8 ? 3 : 4)
gemm4_gfx906_smem_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    static_assert((WARPS * 32) % 64 == 0, "gfx906 requires block size multiple of 64");
    constexpr int SUBS = 8 / R;
    __shared__ __align__(16) int4 sx[8][32];
    __shared__ float sxd[8][16];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    const int nc_lim = FULL8 ? 8 : ncols;

    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

#pragma unroll 1
    for (int st = 0; st < steps; ++st) {
        for (int tc = warp; tc < nc_lim; tc += WARPS) {
            const int4 x = __ldg(xv + (size_t) tc * (n_in / 16) + st * 32);
            sx[tc][lane] = x;
            if ((lane & 1) == 0) sxd[tc][lane >> 1] = __ldg(xd + (size_t) tc * nb + st * 16 + (lane >> 1));
        }
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = __ldg(wq + (size_t) st * 256 + r * 32);
            // Add 120 to each nibble (0..15) without a carry, then flip the byte sign bit: [-8, 7].
            const auto centered = [](uint32_t x) { return (int) (((x & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u); };
            w[r] = make_int4(centered(raw.x), centered(raw.x >> 4), centered(raw.y), centered(raw.y >> 4));
            dw[r] = __half2float(__ldg(wd + (size_t) st * 128 + r * 16));
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if constexpr (!FULL8) {
                if (c >= ncols) break;
            }
            const int4 x = sx[c][lane];
            const float xsc = sxd[c][lane >> 1];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xsc, (float) isum, acc[r][c]);
            }
        }
        __syncthreads();
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

template <int WARPS, int R, bool FULL8>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 8 ? 3 : 4)
gemm8_gfx906_smem_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    static_assert((WARPS * 32) % 64 == 0, "gfx906 requires block size multiple of 64");
    constexpr int SUBS = 8 / R;
    __shared__ __align__(16) int4 sx[8][32];
    __shared__ float sxd[8][16];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane + sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    const int nc_lim = FULL8 ? 8 : ncols;

    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

#pragma unroll 1
    for (int st = 0; st < steps; ++st) {
        for (int tc = warp; tc < nc_lim; tc += WARPS) {
            sx[tc][lane] = __ldg(xv + (size_t) tc * (n_in / 16) + st * 32);
            if ((lane & 1) == 0) sxd[tc][lane >> 1] = __ldg(xd + (size_t) tc * nb + st * 16 + (lane >> 1));
        }
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = __ldg(wq + (size_t) st * 256 + r * 32);
            dw[r] = __half2float(__ldg(wd + (size_t) st * 128 + r * 16));
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if constexpr (!FULL8) {
                if (c >= ncols) break;
            }
            const int4 x = sx[c][lane];
            const float xsc = sxd[c][lane >> 1];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xsc, (float) isum, acc[r][c]);
            }
        }
        __syncthreads();
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

// quantize one 32-block of one row to the planar activation layout (a warp: lane = element)
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int lane = threadIdx.x & 31;
    const float amax = df2_wave_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = __float2int_rn(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

// rows [ncols][K] -> planar; grid (ceil(K / 32 / 8), ncols), 256 threads (a warp per block)
__global__ void quant_rows_kernel(const float* __restrict__ x, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    quant_block(x[(size_t) col * K + blk * 32 + lane], blk, col, K, xq, xd);
}

// RMS norm of row `col` (N values) then the planar quantization of the normalized values; also writes them when xn != null.  One block of 256 per row.
__global__ void rms_quant_kernel(const float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn, int N, float eps,
                                 int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        quant_block(v, blk, col, N, xq, xd);
    }
}

// conv (as conv_kernel, no residual) then the planar quantization: grid (ceil(H / 32 / 8), rows), 256 threads
__global__ void conv_quant_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base, int H, int group,
                                  int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + lane, groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    quant_block(acc, blk, b, H, xq, xd);
}

// h += conv(x) (the finish convolution with its residual), then RMS norm of the new h with `gamma` -> xn (optional) and the planar quantization.
// One block of 1024 threads per row: a warp owns whole 32-blocks (80 of them for 2560), so the quantization needs no exchange.
__global__ void __launch_bounds__(1024) conv_rms_quant_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                                                              float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn, int H, int group,
                                                              float eps, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groups = H / group, nb = H / 32;
    __shared__ float red[32];
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            v[j] = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = v[j];
            ss += v[j] * v[j];
        }
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
            quant_block(y, blk, b, H, xq, xd);
        }
    }
}

// q and k of the block: per (row, head) RMS norm and rope; blockIdx.y < q_heads is a q head (-> qo, row-major rows), the rest k heads (-> ko)
__global__ void norm_rope_qk_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ gq, const float* __restrict__ gk,
                                    const float* __restrict__ table, float* __restrict__ qo, float* __restrict__ ko, int q_heads, int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* in = isq ? q : k;
    const float* gamma = isq ? gq : gk;
    float* out = isq ? qo : ko;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = in[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gamma[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    out[((size_t) r * heads + h) * HD + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

// the context update's ring write: K norm + rope of (row, head) and the V copy, both into the head-major ring slot pos % slots
__global__ void kv_ring_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk, const int32_t* __restrict__ pos,
                               const float* __restrict__ table, float* __restrict__ kring, float* __restrict__ vring, int slots, int heads, float eps,
                               int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    kring[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    vring[at] = vin[((size_t) r * heads + h) * HD + d];
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

// silu(gate) * up then the planar quantization: grid (ceil(I / 32 / 8), rows), 256 threads
__global__ void swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up, int I, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const size_t i = (size_t) b * I + blk * 32 + lane;
    const float g = gate[i];
    quant_block(g / (1.0f + __expf(-g)) * up[i], blk, b, I, xq, xd);
}

template<bool Q4>
__global__ void tile_kernel(const uint8_t* blocks, uint8_t* codes, uint8_t* scales, int n_in, int64_t count) {
    const int64_t block = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block < count) df2_tile_block<Q4>(blocks, codes, scales, n_in, block);
}

// Share a draft activation block across 64 output rows, not across K
// fragments. Uniform indices let gfx906 load it into scalar registers.
template<int T>
__global__ void subset_head_kernel(const uint4* __restrict__ codes, const half* __restrict__ scales,
                                   const int4* __restrict__ x, const float* __restrict__ xd,
                                   float* __restrict__ logits, int n) {
    const int row = blockIdx.x * 64 + threadIdx.x;
    float sum[T]{};
#pragma unroll 4
    for (int b = 0; b < 64; ++b) {
        const int index = (blockIdx.x * 64 + b) * 64 + threadIdx.x;
        const uint4 q = codes[index];
        const unsigned u[4] = {q.x, q.y, q.z, q.w};
        const float scale = __half2float(scales[index]);
        int w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned nibble = (u[j % 4] >> (j / 4 * 4)) & 0x0f0f0f0fu;
            w[j] = int((nibble + 0x78787878u) ^ 0x80808080u);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int k = t * 64 + b;
            const int4 a = x[k * 2], c = x[k * 2 + 1];
            const int v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
            int dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = STRATA_DP4A(w[j], v[j], dot);
            sum[t] = fmaf(scale * xd[k], float(dot), sum[t]);
        }
    }
    if (row < n) {
#pragma unroll
        for (int t = 0; t < T; ++t) logits[t * n + row] = sum[t];
    }
}

// ---- top-16
constexpr int TK_CHUNK_MAX = 4096;
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

__global__ void topk_part_kernel(const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float vals[TK_CHUNK_MAX];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int win;
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    for (int i = tid; i < cs; i += 256) vals[i] = (c0 + i < c1) ? logits[(size_t) row * n + c0 + i] : -INFINITY;
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = tid; i < cs; i += 256)
            if (better(vals[i], i, bv, bi)) { bv = vals[i]; bi = i; }
        df2_topk_step<16>(bv, bi);
        df2_topk_step<8>(bv, bi);
        df2_topk_step<4>(bv, bi);
        df2_topk_step<2>(bv, bi);
        df2_topk_step<1>(bv, bi);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
            cval[o] = v;
            cidx[o] = v == -INFINITY ? -1 : c0 + ix;
            win = ix;
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        __syncthreads();
    }
}

__global__ void topk_merge_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx, const int32_t* __restrict__ idx_map,
                                  float* __restrict__ val, int32_t* __restrict__ tok) {
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    __shared__ float sv[NC];
    __shared__ int si[NC];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < NC; i += 256) { sv[i] = cval[(size_t) row * NC + i]; si[i] = cidx[(size_t) row * NC + i]; }
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < NC; i += 256)
            if (si[i] >= 0 && better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
        df2_topk_step3<16>(bv, bi, bp);
        df2_topk_step3<8>(bv, bi, bp);
        df2_topk_step3<4>(bv, bi, bp);
        df2_topk_step3<2>(bv, bi, bp);
        df2_topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            if (p >= 0) { si[p] = -1; }
            val[row * kDf2TopK + k] = v;
            tok[row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
    }
}

// one value / eight values of a ggml Q4_0 row of 256 (8 blocks of 18 bytes: fp16 d, then 16 bytes with value i in the low nibble of byte i and value i + 16 in the high one)
__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

// ---- the selector's walk: one block of 256 threads
template <bool Q4>
__global__ void select_kernel(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                              const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
                              const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor_tok;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
        else vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kDf2TopK + j];
            float acc = 0.0f;
            if (Q4) {
                const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            } else {
                const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                    acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) sc[j] = unary[i * kDf2TopK + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

__global__ void tap_rows_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void tap_gr_kernel(const float* __restrict__ R, int64_t R_stride, const float* __restrict__ bo, int64_t bo_stride,
                              const float* __restrict__ inject, int64_t inj_stride, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float wsum = 0.0f, rs = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float x = inject[(size_t) r * inj_stride + c] / (float) hc;
        wsum += 2.0f / (1.0f + expf(-x));
        rs += R[(size_t) r * R_stride + (size_t) c * n + i];
    }
    out[(size_t) r * out_stride + i] = (rs + bo[(size_t) r * bo_stride + i] * wsum) / (float) hc;
}

}  // namespace

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream) {
    tap_gr_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, R_stride, bo, bo_stride, inject, inj_stride, out,
                                                                                                  out_stride, n_embd, hc);
    check("tap_gr");
}

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group,
              void* stream) {
    const int n = rows * H;
    conv_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, resid, out, rows, H, group);
    check("conv");
}

void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
    rope_table_kernel<<<rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, theta, table);
    check("rope_table");
}

void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream) {
    norm_rope_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(in, in_stride, gamma, pos, rope_table, out, slot_mod, heads, eps);
    check("norm_rope");
}

void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream) {
    const int n = rows * cols;
    copy_rows_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(in, out, pos, slot_mod, rows, cols);
    check("copy_rows");
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch,
                   int n_kv, int gqa) {
    if (n_kv < 1 || gqa < 4 || (gqa % 4) != 0) throw std::invalid_argument("df2_attention: unsupported head geometry");
    const int n_qgroups = n_kv * (gqa / 4);
    if (!df2_attn_gfx906_enabled()) throw std::runtime_error("DFlash2 attention requires gfx906");
    attn_part_gfx906_kernel<<<dim3(n_qgroups, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, tag, epoch, n_kv, gqa);
    check("attn_part_gfx906");
    attn_merge_kernel<<<n_qgroups * 32, HD, 0, (cudaStream_t) stream>>>(part, static_cast<int8_t*>(xq), xd, n_qgroups);
    check("attn_merge");
}

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream) {
    if (H > 3 * 1024) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    conv_rms_quant_kernel<<<rows, 1024, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd);
    check("conv_rms_quant");
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    norm_rope_qk_kernel<<<dim3(rows, q_heads + k_heads), HD, 0, (cudaStream_t) stream>>>(q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    kv_ring_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring");
}

void df2_rope_inv(float theta, double* inv, void* stream) {
    rope_inv_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(theta, inv);
    check("rope_inv");
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream) {
    rope_table_inv_kernel<<<rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, inv, table);
    check("rope_table_inv");
}

void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream) {
    if (rows <= 0) return;
    iota_pos_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, pos0, rows);
    check("iota_pos");
}

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream) {
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1) throw std::invalid_argument("df2_gemm: unsupported shape");
    Df2Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
        if (mats[i].q4 != mats[0].q4) throw std::invalid_argument("df2_gemm: one launch, one weight format");
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in / (mats[i].q4 ? 2 : 1)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
    if (ncols > 8) {
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = (ncols - c0 < 8) ? (ncols - c0) : 8;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_gemm(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, stream);
        }
        return;
    }
    if ((rows % 8) == 0 && (n_in % 512) == 0) {
        const bool big16 = rows > 640 && (rows % 16) == 0;
        if (mats[0].q4) {
                if (ncols == 8) {
                    if (!big16) gemm4_gfx906_smem_kernel<4, 1, true><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                    else        gemm4_gfx906_smem_kernel<8, 2, true><<<rows / 16, 256, 0, st>>>(segs, xqp, xd, n_in, ncols);
                } else {
                    if (!big16) gemm4_gfx906_smem_kernel<4, 1, false><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                    else        gemm4_gfx906_smem_kernel<8, 2, false><<<rows / 16, 256, 0, st>>>(segs, xqp, xd, n_in, ncols);
                }
                check("gemm4_gfx906_smem");
        } else {
            if (ncols == 8) {
                if (!big16) gemm8_gfx906_smem_kernel<4, 1, true><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                else        gemm8_gfx906_smem_kernel<8, 2, true><<<rows / 16, 256, 0, st>>>(segs, xqp, xd, n_in, ncols);
            } else {
                if (!big16) gemm8_gfx906_smem_kernel<4, 1, false><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                else        gemm8_gfx906_smem_kernel<8, 2, false><<<rows / 16, 256, 0, st>>>(segs, xqp, xd, n_in, ncols);
            }
            check("gemm8_gfx906_smem");
        }
        return;
    }
    throw std::invalid_argument("df2_gemm: unsupported gfx906 tile");
}

void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    tile_kernel<true><<<static_cast<unsigned>((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs), static_cast<uint8_t*>(dpl), n_in, count);
    check("q4_tile");
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    quant_rows_kernel<<<dim3((K / 32 + 7) / 8, ncols), 256, 0, (cudaStream_t) stream>>>(x, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    rms_quant_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(h, gamma, xn, N, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream) {
    conv_quant_kernel<<<dim3((H / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, H, group, static_cast<int8_t*>(xq), xd);
    check("conv_quant");
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    swiglu_quant_kernel<<<dim3((I / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) stream>>>(gate, up, I, static_cast<int8_t*>(xq), xd);
    check("swiglu_quant");
}

void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    tile_kernel<false><<<static_cast<unsigned>((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs), static_cast<uint8_t*>(dpl), n_in, count);
    check("q8_tile");
}

void df2_subset_head(const void* weights, const void* xq, const float* xd, float* logits, int n, int rows, void* stream) {
    const auto* codes = static_cast<const uint4*>(weights);
    const auto* scales = reinterpret_cast<const half*>(codes + df2_head_rows(n) * 64);
    const auto* x = static_cast<const int4*>(xq);
    const auto launch = [&](auto kernel) {
        kernel<<<df2_head_rows(n) / 64, 64, 0, (cudaStream_t) stream>>>(codes, scales, x, xd, logits, n);
    };
    switch (rows) {
        case 1: launch(subset_head_kernel<1>); break;
        case 2: launch(subset_head_kernel<2>); break;
        case 3: launch(subset_head_kernel<3>); break;
        case 4: launch(subset_head_kernel<4>); break;
        case 5: launch(subset_head_kernel<5>); break;
        case 6: launch(subset_head_kernel<6>); break;
        case 7: launch(subset_head_kernel<7>); break;
        default: throw std::invalid_argument("df2_subset_head: invalid width");
    }
    check("subset_head");
}

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    topk_part_kernel<<<dim3(rows, kDf2TopBlocks), 256, 0, (cudaStream_t) stream>>>(logits, n, cval, cidx);
    check("topk_part");
    topk_merge_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(cval, cidx, idx_map, val, tok);
    check("topk_merge");
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    if (cb_q4) select_kernel<true><<<1, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    else select_kernel<false><<<1, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    check("select");
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, out, out_stride, n_embd, hc);
    check("tap_rows");
}

}  // namespace strata::kernels
