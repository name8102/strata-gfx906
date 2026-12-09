// MI50 prompt recurrence, in 16-token WY chunks (see gdn_chunk.hpp).
// The preparation computes the Gram matrices once per query/key head, then builds the
// decayed P and (I + A)^-1 for each of its value heads.
// The scan applies the inverse to beta * (V - exp(g) K S0), then updates the FP32
// state and computes Q exp(g) S0 + P delta. State and delta have temporary FP16
// operands for v_dot2 only. Segmenting keeps the weight stream near the scan.
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "gfx906_kit/core/math_intrinsics.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace strata::prefill {
namespace {
constexpr auto G = core::kCompiledGeometry;
constexpr int S = G.ssm_state_size, HV = G.ssm_v_heads, HK = G.ssm_k_heads, C = G.ssm_conv_channels;
constexpr int CH = 16, KP = S / 2, CP = CH / 2, SEG = 32, B = 512;
static_assert(S == 128);
constexpr float Scale = 64.0f;
using Pair = unsigned int;
constexpr int Groups = B / S, R = S / Groups, Tokens = CH / Groups;
// A wave owns consecutive value columns and a group of adjacent row pairs.
// Pack weight rows in that wave order so the inner scan can read them via LDS b128.
static __device__ __forceinline__ int row_at(int i, int group) {
    return ((i / 2) * Groups + group) * 2 + (i & 1);
}
static __device__ __forceinline__ Pair pack(float a, float b) {
    return __builtin_bit_cast(Pair, __floats2half2_rn(a, b));
}
struct alignas(16) Gram {
    Pair k[KP][CH], q[KP][CH];  // [key pair][token]
    Pair kt[CP][S];           // [token pair][key]
    float a[CH][CH], p[CH][CH];
};
struct alignas(16) Chunk {
    Pair p[CP][CH], inv[CP][CH];   // [source token pair][output token]
    float b[CH], ge[CH], tail[CH];
};
static __device__ __forceinline__ int ordered(int i, int n) {
    return row_at(i % (n / Groups), i / (n / Groups));
}

__global__ void __launch_bounds__(256) wy_gram(Gram* gram, const float* h, int ntok, int nch) {
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, base = ch * CH;
    Gram& out = gram[qh * nch + ch];
    __shared__ Pair keys[CH][KP + 4], queries[CH][KP + 4];
    for (int i = tid; i < CH * KP; i += blockDim.x) {
        const int t = i / KP, r = 2 * (i % KP);
        const float* x = h + size_t(base + t) * C + qh * S + r;
        const bool valid = base + t < ntok;
        keys[t][r / 2] = valid ? pack(x[HK * S], x[HK * S + 1]) : 0;
        queries[t][r / 2] = valid ? pack(x[0], x[1]) : 0;
    }
    __syncthreads();
    constexpr int GR = 4;
    const int lane = tid % GR;
    for (int i = tid / GR; i < CH * CH; i += blockDim.x / GR) {
        const int t = i / CH, j = i % CH;
        float kk = 0.0f, qk = 0.0f;
        if (j <= t) {
#pragma unroll 4
            for (int r = lane; r < KP; r += GR) {
                const Pair right = keys[j][r];
                kk = gfx906::fdot2(keys[t][r], right, kk);
                qk = gfx906::fdot2(queries[t][r], right, qk);
            }
#pragma unroll
            for (int d = GR / 2; d; d /= 2) {
                kk += __shfl_xor(kk, d, GR);
                qk += __shfl_xor(qk, d, GR);
            }
        }
        if (!lane) { out.a[t][j] = kk; out.p[t][j] = qk; }
    }
    auto unpack = [](Pair x) { return __half22float2(__builtin_bit_cast(__half2, x)); };
    for (int i = tid; i < CP * S; i += blockDim.x) {
        const int t = 2 * (i / S), j = ordered(i % S, S);
        const float2 k0 = unpack(keys[t][j / 2]), k1 = unpack(keys[t + 1][j / 2]);
        out.kt[t / 2][i % S] = (j & 1) ? pack(k0.y * Scale, k1.y * Scale) : pack(k0.x * Scale, k1.x * Scale);
    }
    for (int i = tid; i < KP * CH; i += blockDim.x) {
        const int t = ordered(i % CH, CH);
        out.k[i / CH][i % CH] = keys[t][i / CH];
        out.q[i / CH][i % CH] = queries[t][i / CH];
    }
}

__global__ void __launch_bounds__(256) wy_prepare(Chunk* chunks, const Gram* gram, const float* gate,
                                                 const float* beta, int ntok, int nch) {
    const int head = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x;
    const int base = ch * CH, qh = STRATA_GDN_QH(head, HK, HV);
    Chunk& out = chunks[head * nch + ch];
    const Gram& src = gram[qh * nch + ch];
    __shared__ float g[CH], b[CH], a[CH][CH], inv[CH][CH + 1];
    if (tid < CH) {
        const int token = base + tid;
        // A gate below -32 already retains < 1.27e-14 of the previous state. Clamp it to
        // keep the subtraction of two log prefixes accurate, even around a near-hard reset.
        float x = token < ntok ? fmaxf(-32.0f, gate[token * HV + head]) : 0.0f;
#pragma unroll
        for (int j = 1; j < CH; j *= 2) {
            const float prev = __shfl_up(x, j, CH);
            if (tid >= j) x += prev;
        }
        const float end = __shfl(x, CH - 1, CH);
        g[tid] = x;
        out.ge[tid] = expf(x);
        out.tail[tid] = expf(end - x);
        b[tid] = token < ntok ? beta[token * HV + head] : 0.0f;
        out.b[tid] = b[tid];
    }
    __syncthreads();
    for (int i = tid; i < CH * CH; i += blockDim.x) {
        const int t = i / CH, j = i % CH;
        a[t][j] = j < t ? src.a[t][j] * expf(g[t] - g[j]) * b[t] : 0.0f;
    }
    for (int i = tid; i < CP * CH; i += blockDim.x) {
        const int t = ordered(i % CH, CH), j = 2 * (i / CH);
        out.p[j / 2][i % CH] = pack(j <= t ? src.p[t][j] * expf(g[t] - g[j]) * Scale : 0.0f,
                                     j + 1 <= t ? src.p[t][j + 1] * expf(g[t] - g[j + 1]) * Scale : 0.0f);
    }
    __syncthreads();
    if (tid < CH) {
        float solved[CH]{};
#pragma unroll
        for (int t = 0; t < CH; ++t) {
            float x = t == tid ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < t; ++j) x = fmaf(-a[t][j], solved[j], x);
            solved[t] = x;
            inv[t][tid] = x;
        }
    }
    __syncthreads();
    for (int i = tid; i < CP * CH; i += blockDim.x) {
        const int t = ordered(i % CH, CH), j = 2 * (i / CH);
        out.inv[j / 2][i % CH] = pack(inv[t][j], inv[t][j + 1]);
    }
}

__global__ void __launch_bounds__(B, 2) wy_scan(float* state, float* oc, const Chunk* chunks, const Gram* gram,
                                               const float* h, int ntok, int nch) {
#if defined(STRATA_GDN_PAIR_GROUPED)
    const int head = blockIdx.y;
#else
    const int head = blockIdx.y / (HV / HK) + (blockIdx.y % (HV / HK)) * HK;
#endif
    const int qh = STRATA_GDN_QH(head, HK, HV), tid = threadIdx.x, col = tid % S, rp = tid / S;
    __shared__ uint4 k[KP * CH / 4], q[KP * CH / 4], kd[CP * S / 4], p[CP * CH / 4], inv[CP * CH / 4];
    __shared__ Pair sp[KP][S], dp[CP][S], dp_tail[CP][S];
    float st[R];
    // Pair adjacent rows in one lane, so the FP16 operand can be packed without a shuffle.
    auto row = [&](int i) { return row_at(i, rp); };
#pragma unroll
    for (int i = 0; i < R; ++i) st[i] = state[(row(i) * HV + head) * S + col];
    const float norm = rsqrtf(float(S)) / Scale;
    for (int ch = 0; ch < nch; ++ch) {
        const Chunk& x = chunks[head * nch + ch];
        const Gram& g = gram[qh * nch + ch];
        for (int i = tid; i < CH * KP / 4; i += blockDim.x) {
            k[i] = reinterpret_cast<const uint4*>(&g.k[0][0])[i];
            q[i] = reinterpret_cast<const uint4*>(&g.q[0][0])[i];
            kd[i] = reinterpret_cast<const uint4*>(&g.kt[0][0])[i];
        }
        for (int i = tid; i < CH * CP / 4; i += blockDim.x) {
            p[i] = reinterpret_cast<const uint4*>(&x.p[0][0])[i];
            inv[i] = reinterpret_cast<const uint4*>(&x.inv[0][0])[i];
        }
        float vs[Tokens], gs[Tokens], bs[Tokens], ts[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int tok = ch * CH + row(t);
            bs[t] = x.b[row(t)];
            gs[t] = x.ge[row(t)];
            ts[t] = x.tail[row(t)];
            vs[t] = tok < ntok ? h[size_t(tok) * C + (2 * HK + head) * S + col] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < R; i += 2) sp[row(i) / 2][col] = pack(st[i], st[i + 1]);
        __syncthreads();
        float ds[Tokens]{}, ys[Tokens]{};
#pragma unroll 2
        for (int kk = 0; kk < KP; ++kk) {
            const Pair sk = sp[kk][col];
#pragma unroll
            for (int t = 0; t < Tokens; t += 4) {
                const uint4 wk = k[kk * (CH / 4) + rp * (Tokens / 4) + t / 4];
                const uint4 qk = q[kk * (CH / 4) + rp * (Tokens / 4) + t / 4];
                ds[t] = gfx906::fdot2(wk.x, sk, ds[t]);
                ds[t + 1] = gfx906::fdot2(wk.y, sk, ds[t + 1]);
                ds[t + 2] = gfx906::fdot2(wk.z, sk, ds[t + 2]);
                ds[t + 3] = gfx906::fdot2(wk.w, sk, ds[t + 3]);
                ys[t] = gfx906::fdot2(qk.x, sk, ys[t]);
                ys[t + 1] = gfx906::fdot2(qk.y, sk, ys[t + 1]);
                ys[t + 2] = gfx906::fdot2(qk.z, sk, ys[t + 2]);
                ys[t + 3] = gfx906::fdot2(qk.w, sk, ys[t + 3]);
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            ds[t] = bs[t] * (vs[t] - ds[t] * gs[t]);
            ys[t] *= gs[t] * Scale;
        }
#pragma unroll
        for (int t = 0; t < Tokens; t += 2) dp[row(t) / 2][col] = pack(ds[t], ds[t + 1]);
        __syncthreads();
        float dsol[Tokens]{};
#pragma unroll 1
        for (int kk = 0; kk < CP; ++kk) {
            const Pair rhs = dp[kk][col];
#pragma unroll
            for (int t = 0; t < Tokens; t += 4) {
                const uint4 tv = inv[kk * (CH / 4) + rp * (Tokens / 4) + t / 4];
                dsol[t] = gfx906::fdot2(tv.x, rhs, dsol[t]);
                dsol[t + 1] = gfx906::fdot2(tv.y, rhs, dsol[t + 1]);
                dsol[t + 2] = gfx906::fdot2(tv.z, rhs, dsol[t + 2]);
                dsol[t + 3] = gfx906::fdot2(tv.w, rhs, dsol[t + 3]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < Tokens; t += 2) {
            dp[row(t) / 2][col] = pack(dsol[t], dsol[t + 1]);
            dp_tail[row(t) / 2][col] = pack(dsol[t] * ts[t], dsol[t + 1] * ts[t + 1]);
        }
        __syncthreads();
        const float decay = x.ge[CH - 1];
#pragma unroll
        for (int i = 0; i < R; ++i) st[i] *= decay * Scale;
#pragma unroll 1
        for (int kk = 0; kk < CP; ++kk) {
            const Pair d = dp[kk][col];
            const Pair dt = dp_tail[kk][col];
#pragma unroll
            for (int i = 0; i < R; i += 4) {
                const uint4 v = kd[kk * (S / 4) + rp * (R / 4) + i / 4];
                st[i] = gfx906::fdot2(v.x, dt, st[i]);
                st[i + 1] = gfx906::fdot2(v.y, dt, st[i + 1]);
                st[i + 2] = gfx906::fdot2(v.z, dt, st[i + 2]);
                st[i + 3] = gfx906::fdot2(v.w, dt, st[i + 3]);
            }
#pragma unroll
            for (int t = 0; t < Tokens; t += 4) {
                const uint4 v = p[kk * (CH / 4) + rp * (Tokens / 4) + t / 4];
                ys[t] = gfx906::fdot2(v.x, d, ys[t]);
                ys[t + 1] = gfx906::fdot2(v.y, d, ys[t + 1]);
                ys[t + 2] = gfx906::fdot2(v.z, d, ys[t + 2]);
                ys[t + 3] = gfx906::fdot2(v.w, d, ys[t + 3]);
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i) st[i] *= 1.0f / Scale;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int tok = ch * CH + row(t);
            if (tok < ntok) oc[(size_t(tok) * HV + head) * S + col] = ys[t] * norm;
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < R; ++i) state[(row(i) * HV + head) * S + col] = st[i];
}

struct Workspace {
    Chunk* data = nullptr;
    Gram* gram = nullptr;
    int capacity = 0;
    int supported = -1;
    cudaEvent_t used = nullptr;
    cudaStream_t stream = nullptr;
    bool pending = false;
    ~Workspace() {
        if (data) (void) cudaFree(data);
        if (gram) (void) cudaFree(gram);
        if (used) (void) cudaEventDestroy(used);
    }
};

bool unavailable(cudaError_t e) {
    if (e == cudaSuccess) return false;
    (void) cudaGetLastError();
    return true;
}
}  // namespace

bool gdn_wy_gfx906(float* state, const float* h, const float* gate, const float* beta, float* oc,
                   int64_t T, void* stream) {
    int device = 0;
    if (T <= 0 || unavailable(cudaGetDevice(&device))) return false;
    static thread_local std::unordered_map<int, Workspace> workspaces;
    auto& w = workspaces[device];
    if (w.supported < 0) {
        cudaDeviceProp properties{};
        w.supported = !unavailable(cudaGetDeviceProperties(&properties, device)) &&
                      std::strncmp(properties.gcnArchName, "gfx906", 6) == 0;
    }
    if (!w.supported) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    if (!w.used && unavailable(cudaEventCreateWithFlags(&w.used, cudaEventDisableTiming))) return false;
    // A device's workspace can be reused by different layer streams on this host thread.
    if (w.pending && w.stream != cs && unavailable(cudaStreamWaitEvent(cs, w.used, 0))) return false;
    const int cap = int(std::min<int64_t>(SEG, (T - 1) / CH + 1));
    if (w.capacity < cap) {
        Chunk* ptr = nullptr;
        if (unavailable(cudaMalloc(&ptr, size_t(cap) * HV * sizeof(Chunk)))) return false;
        Gram* gram = nullptr;
        if (unavailable(cudaMalloc(&gram, size_t(cap) * HK * sizeof(Gram)))) {
            (void) cudaFree(ptr);
            return false;
        }
        if (w.data) (void) cudaFree(w.data);
        if (w.gram) (void) cudaFree(w.gram);
        w.gram = gram;
        w.data = ptr;
        w.capacity = cap;
    }
    for (int64_t offset = 0; offset < T; offset += CH * SEG) {
        const int n = int(std::min<int64_t>(CH * SEG, T - offset)), nch = (n + CH - 1) / CH;
        wy_gram<<<dim3(nch, HK), 256, 0, cs>>>(w.gram, h + offset * C, n, nch);
        wy_prepare<<<dim3(nch, HV), 256, 0, cs>>>(w.data, w.gram, gate + offset * HV, beta + offset * HV, n, nch);
        wy_scan<<<dim3(1, HV), B, 0, cs>>>(state, oc + offset * HV * S, w.data, w.gram, h + offset * C, n, nch);
    }
    if (auto e = cudaEventRecord(w.used, cs); e != cudaSuccess) {
        std::fprintf(stderr, "GDN WY: %s\n", cudaGetErrorString(e));
        std::abort();   // state may have been updated; there is no safe fallback after enqueue
    }
    w.pending = true;
    w.stream = cs;
    return true;
}
}  // namespace strata::prefill
