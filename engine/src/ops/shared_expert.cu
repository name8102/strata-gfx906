#include "strata/ops/moe.hpp"
#include "strata/ops/projection.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/diagnostics/operator_trace.hpp"
#include "../kernels/cuda/mmvf_2048.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cassert>
#include <stdexcept>

namespace strata::ops {
namespace {
constexpr int THREADS = 128;

template<class Launch>
void narrow_window(int rows, Launch launch) {
    switch (rows) {
        case 1: return launch.template operator()<1>();
        case 2: return launch.template operator()<2>();
        case 3: return launch.template operator()<3>();
        case 4: return launch.template operator()<4>();
        case 5: return launch.template operator()<5>();
        case 6: return launch.template operator()<6>();
        case 7: return launch.template operator()<7>();
        case 8: return launch.template operator()<8>();
        default: throw std::invalid_argument("unsupported expert window width");
    }
}

// The router needs FP32 X. Expert projections need the same X quantized.
// Give the pack separate blocks so neither has to wait for the other.
template<int T>
__global__ void __launch_bounds__(128) router_and_pack(const float* x, const uint16_t* w, float* scores,
                                                       Q8_1Block* packed) {
    if (blockIdx.x < 256) {
        kernels::mmvf_2048_row<T>(x, w, scores, 256, blockIdx.x);
        return;
    }
    const int i = (blockIdx.x - 256) * 128 + threadIdx.x;
    const int lane = i % 32;
    const float v = x[i];
    float peak = fabsf(v), sum = v;
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        peak = fmaxf(peak, __shfl_xor(peak, offset, 32));
        sum += __shfl_xor(sum, offset, 32);
    }
    const float d = kernels::q8_1_finite(peak / 127.0f);
    auto& a = packed[i / 32];
    a.codes[lane] = kernels::q8_1_quant(v, d, peak);
    if (lane == 0) {
        a.scale = __half_as_ushort(__float2half(d));
        a.sum = __half_as_ushort(__float2half(kernels::q8_1_finite(sum)));
    }
}

// These projections have no dependencies on each other. Give the BF16
// logit one block in the Q8 grid instead of a separate single-block launch.
template<int T>
__global__ void __launch_bounds__(128) shared_projections(
        const float* x, const uint8_t* xq, const int8_t* gate, const int8_t* up,
        const uint16_t* weight, float* g, float* u, float* scale) {
    if (blockIdx.x == 0) {
        kernels::mmvf_2048_row<T>(x, weight, scale, 1, 0);
        return;
    }
    namespace ts = kernels::s26ts;
    const int block = blockIdx.x - 1;
    const int tid = threadIdx.x, lane = tid % 32;
    const int row = (block % 128) * 4 + tid / 32;
    const auto* base = block < 128 ? gate : up;
    const auto* scales = reinterpret_cast<const half*>(base + 512 * 2048);
    constexpr int words = T * 64 * sizeof(Q8_1Block) / sizeof(int);
    __shared__ int tile[words];
    for (int i = tid; i < words; i += 128) tile[i] = reinterpret_cast<const int*>(xq)[i];
    __syncthreads();

    constexpr int P = ts::pow2_ceil(T);
    float acc[P]{};
#pragma unroll
    for (int c = lane; c < 128; c += 32) {
        const int4 v = reinterpret_cast<const int4*>(base)[128 * row + c];
        const float dw = __half2float(scales[row * 64 + c / 2]);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const auto& a = reinterpret_cast<const Q8_1Block*>(tile)[k * 64 + c / 2];
            const auto* p = reinterpret_cast<const int*>(a.codes) + (c % 2) * 4;
            int dot = STRATA_DP4A(v.x, p[0], 0);
            dot = STRATA_DP4A(v.y, p[1], dot);
            dot = STRATA_DP4A(v.z, p[2], dot);
            dot = STRATA_DP4A(v.w, p[3], dot);
            acc[k] += dw * __half2float(__ushort_as_half(a.scale)) * float(dot);
        }
    }
    const float v = ts::tsum<P>(acc, lane);
    const int j = ts::tsum_token<P>(lane);
    if (j < T && lane == ts::tsum_lane<P>(j)) (block < 128 ? g : u)[j * 512 + row] = v;
}

bool try_shared_projections(F32Rows x, Q8Rows q, const SharedExpertWeights& w,
                            const SharedExpertScratch& y, void* stream) {
    const auto split = [](QuantWeightRows a) -> const int8_t* {
        if (a.ggml_type != 8 || a.rows != 512 || a.columns != 2048 || a.layout == WeightLayout::gguf_rows)
            return nullptr;
        return static_cast<const int8_t*>(a.layout == WeightLayout::q8_split ? a.data : a.split_copy);
    };
    const auto* gate = split(w.gate);
    const auto* up = split(w.up);
    if (!gate || !up || x.rows < 1 || x.rows > 8 || x.columns != 2048 || x.stride != 2048 ||
        q.rows != x.rows || q.columns != 2048 || q.row_bytes != 64 * sizeof(Q8_1Block) ||
        w.scale.rows != 1 || w.scale.columns != 2048 || w.scale.stride != 2048 ||
        y.gate.stride != 512 || y.up.stride != 512 || y.scale.stride != 1 ||
        ((uintptr_t(gate) | uintptr_t(up)) & 15) || (uintptr_t(x.data) & 7) ||
        ((uintptr_t(w.scale.data) | uintptr_t(q.data)) & 3)) return false;
    diagnostics::operator_dispatch("shared expert implementation=gate-up-scale T=%lld", (long long)x.rows);
    const auto st = static_cast<hipStream_t>(stream);
    narrow_window(x.rows, [&]<int T>() {
        shared_projections<T><<<257, 128, 0, st>>>(x.data, q.data, gate, up, w.scale.data,
                                                    y.gate.data, y.up.data, y.scale.data);
    });
    if (const auto e = hipGetLastError(); e != hipSuccess)
        throw std::runtime_error(std::string("shared projections: ") + hipGetErrorString(e));
    return true;
}

__global__ void sigmoid_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-g[t]));
        out[(size_t) t * n + i] *= gt;
    }
}

__global__ void sigmoid_scale_rows_vec4_kernel(float4* __restrict__ out4, const float* __restrict__ g, int n4) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-__ldg(g + t)));
        float4 v = out4[(size_t) t * n4 + i];
        v.x *= gt;
        v.y *= gt;
        v.z *= gt;
        v.w *= gt;
        out4[(size_t) t * n4 + i] = v;
    }
}

void launch_sigmoid_scale_rows(float* out, const float* g, int n_embd, int n_tok, hipStream_t cs) {
    if ((n_embd & 3) == 0 && ((uintptr_t) out & 15u) == 0) {
        const int n4 = n_embd >> 2;
        sigmoid_scale_rows_vec4_kernel<<<dim3((unsigned) ((n4 + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            reinterpret_cast<float4*>(out), g, n4);
    } else {
        sigmoid_scale_rows_kernel<<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            out, g, n_embd);
    }
}

}  // namespace

void project_expert_router(F32Rows x, BF16Rows w, F32Output scores, Q8Output q, void* stream) {
    assert(x.rows == scores.rows && x.rows == q.rows && x.columns == q.columns);
    assert(q.row_bytes == activation_row_bytes(ActivationFormat::q8_1, x.columns));
    if (x.rows < 1 || x.rows > 8 || x.columns != 2048 || x.stride != 2048 ||
        w.rows != 256 || w.columns != 2048 || w.stride != 2048 ||
        scores.columns != 256 || scores.stride != 256 || (uintptr_t(x.data) & 7) ||
        ((uintptr_t(w.data) | uintptr_t(q.data)) & 3)) {
        quantize_for_projection(x, q, stream);
        project(x, w, scores, stream);
        return;
    }
    diagnostics::operator_dispatch("expert router=bf16-mmvf+pack T=%lld", (long long)x.rows);
    const auto st = static_cast<hipStream_t>(stream);
    narrow_window(x.rows, [&]<int T>() {
        router_and_pack<T><<<256 + 16 * T, 128, 0, st>>>(x.data, w.data, scores.data,
                                                          reinterpret_cast<Q8_1Block*>(q.data));
    });
    if (const auto e = hipGetLastError(); e != hipSuccess)
        throw std::runtime_error(std::string("expert router: ") + hipGetErrorString(e));
}

void project_shared_expert(F32Rows input, Q8Rows quantized, const SharedExpertWeights& w,
                           const SharedExpertScratch& s, F32Output output, void* stream) {
    assert(s.hidden.rows == input.rows && s.hidden.columns == w.down.columns);
    assert(s.hidden.row_bytes == activation_row_bytes(ActivationFormat::q8_1, s.hidden.columns));
    const bool fused = try_shared_projections(input, quantized, w, s, stream);
    if (!fused) {
        project(quantized, w.gate, s.gate, stream);
        project(quantized, w.up, s.up, stream);
    }
    constexpr int64_t tile = kernels::kWindowMaxT;
    for (int64_t first = 0; first < s.hidden.rows; first += tile)
        kernels::native_swiglu_quantize_q8_1(s.gate.data+first*s.gate.stride, s.up.data+first*s.up.stride,
                                           s.hidden.data+first*s.hidden.row_bytes, s.hidden.columns,
                                           std::min(tile, s.hidden.rows-first), stream);
    project(Q8Rows{s.hidden.data, s.hidden.rows, s.hidden.columns, s.hidden.row_bytes}, w.down, output, stream);
    if (!fused) project(input, w.scale, s.scale, stream);
}

void apply_shared_expert_gate(F32Output output, const float* gate_logits, void* stream) {
    assert(output.stride == output.columns);
    launch_sigmoid_scale_rows(output.data, gate_logits, output.columns, output.rows, static_cast<hipStream_t>(stream));
    const auto status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(std::string("shared expert: ") + hipGetErrorString(status));
}

}  // namespace strata::ops
