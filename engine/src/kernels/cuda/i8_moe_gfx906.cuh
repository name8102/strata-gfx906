// gfx906 IQ grouped GEMM. Included after the common IQ unpackers and I8Args.
// Each block covers 64 routed entries and 128 weight rows (64 gate + 64 up, or 128 down).
// Activation and weight stages are double-buffered in LDS.
constexpr int I8MoeM = 64, I8MoeN = 128;
constexpr int I8MoeThreads = 256, I8MoeLanes = 32;
constexpr size_t I8MoeLdsBudget = 32 * 1024;

template <int T, bool GU, int KStages, bool GlobalGrid>
struct MoeLds {
    static constexpr int KS = KStages;
    static constexpr int AQ = GU ? 8 : 16;
    static constexpr int WS = I8MoeN * KS * 8, AS = I8MoeM * KS * AQ;
    static constexpr int MS = I8MoeN * KS, DS = I8MoeM * KS;
    static constexpr int GW = GlobalGrid ? 0 : i8_grid_words(T), SG = i8_sign_type(T) ? 512 : 0;
    // Select a different LDS bank quad for each set of four rows with the same base bank.
    __device__ static constexpr int wi(int row, int col) { return row * 8 + (col ^ (row & 4)); }
    uint32_t tables[GW + SG ? GW + SG : 1];
    alignas(16) uint32_t w[2][WS], a[2][AS];
    uint32_t m[2][i8_two_scales(T) ? MS : 1];
    float scale[2][MS], ad[2][DS];
};

__device__ __forceinline__ uint4 moe_iq_read4(const uint32_t* src) {
#if defined(__gfx906__)
    using Dwords = uint32_t __attribute__((ext_vector_type(4)));
    Dwords v = *reinterpret_cast<const Dwords*>(__builtin_assume_aligned(src, 16));
    // Keep the load as one vector when its dwords feed separate DOT4 instructions.
    asm("" : "+v"(v));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ float moe_iq_rcp(float x) {
#if defined(__gfx906__)
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0f / x;
#endif
}

template <int T, bool GU, bool Fast, int KS, bool GlobalGrid>
__global__ void __launch_bounds__(I8MoeThreads, 2)
moe_iq_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ tile_off,
              const int32_t* __restrict__ ent_idx, const void* __restrict__ input,
              void* __restrict__ h, float* __restrict__ out, ops::ExpertWeights L) {
    using S = MoeLds<T, GU, KS, GlobalGrid>;
    static_assert(sizeof(S) <= I8MoeLdsBudget, "two IQ MoE tiles must fit in one CU's LDS");
    constexpr int NT = I8MoeThreads, Rows = I8MoeN, BM = I8MoeM, Lanes = I8MoeLanes;
    constexpr int R = Rows / Lanes, Half = Rows / 2;
    constexpr bool WaveGuard = Fast && KS == 1;
    __shared__ S s;
    constexpr int MB = BM / (NT / Lanes), AB = GU ? sizeof(block_q8_1) : sizeof(I8H15Block);
    // Stage one H15 plane per wave to shorten the live global prefetch across DOT4.
    // The high-plane wave also owns the scale. LDS and consumer order are unchanged.
    constexpr int NA = 9, ActivationLoaders = BM * S::KS * (GU ? 1 : 2);
    static_assert(ActivationLoaders <= NT);
    const int tid = threadIdx.x, lane = tid & (Lanes - 1);
    const int ti = blockIdx.x, ng = *n_groups;
    if (ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int e0 = grp_start[lo] + (ti - tile_off[lo]) * BM;
    const int nv = min(BM, grp_start[lo + 1] - e0);
    const int ei = (tid / Lanes) * MB;
    int wave_ei = 0;
#if defined(__gfx906__)
    if constexpr (WaveGuard) wave_ei = __builtin_amdgcn_readfirstlane(ei);
#endif
    const int k = GU ? (int) L.n_embd : (int) L.n_ff;
    const int ns = k / (32 * S::KS);
    const int wr = tid % Rows, wp = tid / Rows;
    const int ea = tid % BM, ap = (tid / BM) % S::KS;
    const bool low_plane = !GU && tid >= BM * S::KS;
    const int src = ea < nv ? (GU ? ent_idx[e0 + ea] : e0 + ea) : 0;
    I8P const ba = i8_uniform(I8_GPTR(input));
    const uint32_t ao = (uint32_t) ((size_t) src * ((k / 32) * AB)) + ap * AB;
    const size_t wo = GU ? ((wr >= Half ? L.up_off : 0) + (size_t) (blockIdx.y * Half + (wr & (Half - 1))) * L.gu_row)
                         : (L.down_off + (size_t) (blockIdx.y * Rows + wr) * L.d_row);
    I8P const bw = i8_uniform(I8_GPTR(grp_ptr[lo]));
    if constexpr (!GlobalGrid) {
        for (int n = tid; n < S::GW; n += NT) s.tables[n] = i8_grid_src<T>()[n];
    }
    if constexpr (i8_sign_type(T)) {
#pragma unroll
        for (uint32_t n = tid; n < 256; n += NT) {
            uint32_t b = n;
            if constexpr (T != 21 && T != 22) b = (b & 127u) | ((__popc(b & 127u) & 1u) << 7);
            uint32_t lo = 0, hi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                lo |= (b & (1u << j)) ? (255u << (8 * j)) : 0;
                hi |= (b & (16u << j)) ? (255u << (8 * j)) : 0;
            }
            reinterpret_cast<uint2*>(s.tables + S::GW)[n] = make_uint2(lo, hi);
        }
    }
    auto load = [&](int st, uint32_t (&w)[I8NR<T>], uint32_t (&a)[NA]) {
        if (wp < S::KS) {
            const int sb = st * S::KS + wp;
            i8_load_bp<T>(bw + (uint32_t) wo + (sb >> 3) * i8_block_bytes(T), sb & 7, w);
        }
        if (tid < ActivationLoaders) {
            I8P p = ba + ao + st * (S::KS * AB);
            if (!low_plane) a[0] = i8_ldw(p);
            p += low_plane ? 36 : 4;
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j + 1] = i8_ldw(p + 4 * j);
        }
    };
    auto stage = [&](int st, uint32_t (&w)[I8NR<T>], uint32_t (&a)[NA]) {
        const int b = st & 1;
        if (wp < S::KS) {
            uint32_t p[I8NW<T>], q[8], kv[4]{};
            int m0, m1;
            float d;
            const int ib = (st * S::KS + wp) & 7;
            i8_pack<T>(w, ib, p);
            i8_convert<T>(p, GlobalGrid ? i8_grid_src<T>() : s.tables, reinterpret_cast<const uint2*>(s.tables + S::GW), kv, q, m0, m1, d, ib);
            const int row = wp * Rows + wr;
            uint32_t* dst = s.w[b];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[S::wi(row, j)] = q[j];
            }
            s.scale[b][row] = i8_two_scales(T) ? d : d * (float) m0;
            if constexpr (i8_two_scales(T)) s.m[b][row] = (uint32_t) m0 | ((uint32_t) m1 << 16);
        }
        if (tid < ActivationLoaders) {
            const int row = ap * BM + ea;
            uint32_t* dst = s.a[b] + row * S::AQ + (low_plane ? 8 : 0);
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = a[j + 1];
            if (!low_plane) s.ad[b][row] = __uint_as_float(a[0]);
        }
    };
    uint32_t wraw[I8NR<T>], araw[NA];
    float acc[MB][R]{};
    load(0, wraw, araw);
    __syncthreads();
    stage(0, wraw, araw);
    __syncthreads();
    for (int st = 0; st < ns; ++st) {
        const int b = st & 1;
        if (st + 1 < ns) load(st + 1, wraw, araw);
#pragma unroll 1
        for (int sb = 0; sb < S::KS; ++sb) {
            uint32_t w[R][8];
            float d[R];
            int m[R][2];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const int row = sb * Rows + lane + Lanes * i;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t* src = s.w[b] + S::wi(row, 4*j);
                    uint4 v = Fast ? moe_iq_read4(src) : *reinterpret_cast<const uint4*>(src);
                    w[i][4*j] = v.x; w[i][4*j+1] = v.y; w[i][4*j+2] = v.z; w[i][4*j+3] = v.w;
                }
                d[i] = s.scale[b][row];
                if constexpr (i8_two_scales(T)) {
                    uint32_t scales = s.m[b][row];
                    m[i][0] = scales & 65535; m[i][1] = scales >> 16;
                }
            }
#pragma unroll
            for (int j = 0; j < MB; ++j) {
                if constexpr (!Fast) {
                    if (ei + (j & ~3) >= nv) continue;
                } else if constexpr (WaveGuard) {
                    // Skip an entry only when both half-waves are out of range.
                    if (wave_ei + j >= nv) continue;
                }
                const int row = sb * BM + ei + j;
                uint32_t a[S::AQ];
                const uint32_t* src = s.a[b] + row * S::AQ;
                const uint4* p = reinterpret_cast<const uint4*>(src);
#pragma unroll
                for (int q = 0; q < S::AQ / 4; ++q) {
                    uint4 v = Fast ? moe_iq_read4(src + 4*q) : p[q];
                    a[4*q] = v.x; a[4*q+1] = v.y; a[4*q+2] = v.z; a[4*q+3] = v.w;
                }
                const float ad = s.ad[b][row];
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    auto contract = [&](int offset) {
                        int sum[2]{};
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            constexpr int half = i8_two_scales(T) ? 4 : 8;
                            if (p % half == 0) sum[p / half] = i8_dot0(w[i][p], a[p + offset]);
                            else sum[p / half] = ggml_cuda_dp4a((int) w[i][p], (int) a[p + offset], sum[p / half]);
                        }
                        if constexpr (i8_two_scales(T)) return (float) (__mul24(m[i][0], sum[0]) + __mul24(m[i][1], sum[1]));
                        else return (float) sum[0];
                    };
                    float v = contract(0);
                    if constexpr (!GU) v = fmaf(254.0f, v, contract(8));
                    acc[j][i] = fmaf(v, d[i] * ad, acc[j][i]);
                }
            }
        }
        // Write only the alternate stage: one barrier suffices even for the H15 input.
        if (st + 1 < ns) stage(st + 1, wraw, araw);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < MB; ++j) if (ei + j < nv) {
        const int e = e0 + ei + j;
        if constexpr (GU) {
#pragma unroll
            for (int ri = 0; ri < R / 2; ++ri) {
                const int col = blockIdx.y * Half + ri * Lanes;
                const float g = acc[j][ri];
                const float den = 1.0f + __expf(-g);
                const float val = (g * moe_iq_rcp(den)) * acc[j][ri + R / 2];
                float amax = fabsf(val);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                const size_t off = (size_t) e * (L.n_ff / 32) + (col + lane) / 32;
                auto* hb = reinterpret_cast<I8H15Block*>(h) + off;
                const float di = amax == 0.0f ? 0.0f : 32258.0f * moe_iq_rcp(amax);
                const int q = max(-32258, min(32258, (int) roundf(val * di)));
                const int hi = (int) roundf((float) q * (1.0f / 254.0f));
                hb->hi[lane] = (int8_t) hi;
                hb->lo[lane] = (int8_t) (q - 254 * hi);
                if (lane == 0) hb->d = amax * (1.0f / 32258.0f);
            }
        } else {
            float* dst = out + (size_t) ent_idx[e] * L.n_embd + blockIdx.y * Rows + lane;
#pragma unroll
            for (int i = 0; i < R; ++i) dst[Lanes * i] = acc[j][i];
        }
    }
}

template <int T, bool GU>
void moe_iq_launch(const I8Args& a, cudaStream_t s) {
    // The local IQ2_S GU codebook is faster than moving it out of LDS to stage K64 with H15.
    constexpr bool Fast = !GU || T != 22;
    constexpr bool local_k64 = sizeof(MoeLds<T, GU, 2, false>) <= I8MoeLdsBudget;
    constexpr bool global_grid = Fast && !local_k64 && sizeof(MoeLds<T, GU, 2, true>) <= I8MoeLdsBudget;
    constexpr int KS = Fast && (local_k64 || global_grid) ? 2 : 1;
    const dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / (I8MoeN / 2) : a.L.n_embd / I8MoeN));
    if constexpr (GU) {
        moe_iq_kernel<T, true, Fast, KS, global_grid><<<grid, I8MoeThreads, 0, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off,
            a.ent_tok, a.x, a.hq, nullptr, a.L);
    } else {
        moe_iq_kernel<T, false, Fast, KS, global_grid><<<grid, I8MoeThreads, 0, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off,
            a.ent_dst, a.hq, nullptr, a.out, a.L);
    }
}
