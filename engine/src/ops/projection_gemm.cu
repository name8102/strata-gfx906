// src/ops/projection_gemm.cu - see include/strata/ops/projection.hpp.
#include "strata/ops/projection.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include <hipblas/hipblas.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "strata/backend/hip/rocblas_gemm.hpp"

#include <hip/hip_fp16.h>
#include "gfx906_kit/gfx906_gemm_epilogue.cuh"
#include "gfx906_kit/core/math_intrinsics.h"

namespace strata::ops {
namespace {
__global__ void bf16_to_f16_rows(const uint16_t* __restrict__ s, __half* __restrict__ d, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) s[i] << 16);
        d[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));   // as hf_sat: a NaN stays NaN
    }
}
}  // namespace

namespace {

void ck(hipblasStatus_t s, const char* what) {
    if (s != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: %s: hipBLAS status %d\n", what, (int) s);
        std::exit(1);
    }
}

}  // namespace

Projection::~Projection() {
    for (void* e : side_ready_)
        if (e) (void) hipEventDestroy((hipEvent_t) e);
    for (void* e : side_free_)
        if (e) (void) hipEventDestroy((hipEvent_t) e);
    if (side_stream_) (void) hipStreamDestroy((hipStream_t) side_stream_);
    if (handle_) hipblasDestroy((hipblasHandle_t) handle_);
    if (tc_w_) hipFree(tc_w_);
    if (tc_x_) hipFree(tc_x_);
    if (!external_ && scratch_) hipFree(scratch_);
}

bool Projection::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, std::string& err) {
    hipblasHandle_t h = nullptr;
    if (const hipblasStatus_t s = hipblasCreate(&h); s != HIPBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: hipblasCreate: hipBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    if (const auto status = hipblasSetStream(h, static_cast<hipStream_t>(stream)); status != HIPBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: hipblasSetStream: status " + std::to_string(status);
        return false;
    }
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

bool Projection::set_dequant_side(uint16_t* scratch2, std::string& err) {
    side_scratch_ = scratch2;
    side_cur_ = 0;
    if (scratch2 == nullptr) return true;
    if (side_stream_ == nullptr) {
        hipStream_t s = nullptr;
        if (const hipError_t e = hipStreamCreateWithFlags(&s, hipStreamNonBlocking); e != hipSuccess) {
            err = std::string("prefill gemm: dequant side stream: ") + hipGetErrorString(e);
            side_scratch_ = nullptr;
            return false;
        }
        side_stream_ = s;
        for (int i = 0; i < 2; ++i) {
            hipEvent_t r = nullptr, f = nullptr;
            const bool made = hipEventCreateWithFlags(&r, hipEventDisableTiming) == hipSuccess &&
                              hipEventCreateWithFlags(&f, hipEventDisableTiming) == hipSuccess;
            side_ready_[i] = r;   // kept even on a failure: the destructor frees what was made
            side_free_[i] = f;
            if (!made) {
                err = "prefill gemm: dequant side events";
                side_scratch_ = nullptr;
                return false;
            }
        }
    }
    // Publish the initial availability on the compute stream.
    for (int i = 0; i < 2; ++i)
        (void) hipEventRecord((hipEvent_t) side_free_[i], (hipStream_t) stream_);
    return true;
}

bool Projection::init(void* stream, int64_t scratch_elems, std::string& err) {
    if (!init_external(stream, nullptr, scratch_elems, err)) return false;
    external_ = false;
    if (scratch_elems > 0) {
        if (const hipError_t e = hipMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != hipSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  hipGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

// Prefill projection and conversion for gfx906.
// Layer-1 portable GPU kernels (widen_rows_f16_inplace_kernel, reduce_widen_f16_kernel, bf16_to_f16_sat_kernel)
// live in include/gfx906_kit/gfx906_gemm_epilogue.cuh.
namespace {
bool grow_u16_gfx906(uint16_t*& p, int64_t& have_u16, int64_t want_u16, hipStream_t st) {
    if (have_u16 >= want_u16) return true;
    if (p) {
        (void) hipStreamSynchronize((hipStream_t) st);
        hipFree(p);
        p = nullptr;
        have_u16 = 0;
    }
    if (hipMalloc((void**) &p, (size_t) want_u16 * 2) != hipSuccess) {
        (void) hipGetLastError();
        p = nullptr;
        return false;
    }
    have_u16 = want_u16;
    return true;
}

constexpr int64_t kGfx906SliceU16 = 32ll << 20;   // 64 MiB of FP16 activations per slice
}  // namespace

void Projection::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16, bool keep_f32) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
    if ((beta == 0.0f && ldx == 0 && K > 0) || x_f16) {
        int64_t w_rows = N;
        int64_t x_rows = x_f16 ? T : std::max<int64_t>(1, std::min<int64_t>(T, kGfx906SliceU16 / K));
        bool fit = false;
        for (;;) {
            if (grow_u16_gfx906(tc_w_, tc_w_elems_, w_rows * K, (hipStream_t) stream_) &&
                (x_f16 || grow_u16_gfx906(tc_x_, tc_x_elems_, x_rows * K, (hipStream_t) stream_))) {
                fit = true;
                break;
            }
            if (w_rows <= 64 && (x_f16 || x_rows <= 64)) break;
            w_rows = std::max<int64_t>(std::min<int64_t>(w_rows, 64), w_rows / 2);
            if (!x_f16) x_rows = std::max<int64_t>(std::min<int64_t>(x_rows, 64), x_rows / 2);
        }
        if (fit) {
            for (int64_t n0 = 0; n0 < N; n0 += w_rows) {
                const int64_t nn = std::min<int64_t>(w_rows, N - n0);
                const unsigned wb = (unsigned) std::min<int64_t>(1024, (nn * K + 255) / 256);
                bf16_to_f16_rows<<<wb, 256, 0, (hipStream_t) stream_>>>(W + n0 * K, (__half*) tc_w_, nn * K);
                if (x_f16) {
                    f16_impl(X, tc_w_, Y + n0, T, nn, K, ldy, 0.0f, keep_f32);
                } else {
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        const unsigned xb = (unsigned) std::min<int64_t>(1024, (n * K + 255) / 256);
                        bf16_to_f16_rows<<<xb, 256, 0, (hipStream_t) stream_>>>(X + t0 * K, (__half*) tc_x_, n * K);
                        f16_impl(tc_x_, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, 0.0f, keep_f32);
                    }
                }
            }
            return;
        }
        if (x_f16) {   // No allocation is needed to fall back to the caller's dequantization scratch.
            const int64_t rows = scratch_elems_ / K;
            if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
            acquire_primary_scratch();
            for (int64_t r = 0; r < N; r += rows) {
                const int64_t n = std::min(rows, N - r);
                bf16_to_f16_rows<<<1024, 256, 0, (hipStream_t) stream_>>>(W + r * K, (__half*) scratch_, n * K);
                f16_impl(X, scratch_, Y + r, T, n, K, ldy, beta, keep_f32);
            }
            release_primary_scratch();
            return;
        }
    }
    const float alpha = 1.0f;
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(hipblasGemmEx((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    HIP_R_16BF, (int) K, X, HIP_R_16BF, (int) (ldx ? ldx : K), &beta, Y, HIP_R_32F, (int) ldy,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
       "hipblasGemmEx");
}

static void half_product(void* handle, void* stream, backend::hip::GemmBinding* tuning, const uint16_t* x,
                         const uint16_t* weight, uint16_t* y, int64_t t, int64_t n, int64_t k, int64_t ldc,
                         ops::Accumulator accumulator, bool allow_solution = true) {
    backend::hip::launch_half(tuning, static_cast<hipblasHandle_t>(handle), static_cast<hipStream_t>(stream),
                             {{x, t, k, k}, {weight, n, k, k}, {y, t, n, ldc}, accumulator}, allow_solution);
}



void Projection::hc_fp16_out(const uint16_t* X, const uint16_t* W, uint16_t* Y, int64_t T, int64_t N, int64_t K,
                       int64_t ldc, bool f16_compute) {
    half_product(handle_, stream_, rocblas_state_, X, W, Y, T, N, K, ldc, f16_compute ? ops::Accumulator::f16 : ops::Accumulator::f32);
}

// [alpha; beta] is one row-major matrix. Convert both operands with the same saturation
// as bf16_to_f16_rows and reuse the compute stream's private weight scratch.
__global__ void pack_bf16_pair_f16(const uint16_t* a, const uint16_t* b, __half* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * n) return;
    const float f = __uint_as_float((uint32_t) (i < n ? a[i] : b[i - n]) << 16);
    out[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}

bool Projection::bf16_pair_f16_out(const uint16_t* X, const uint16_t* a, const uint16_t* b, uint16_t* Y,
                            int64_t T, int64_t N, int64_t K) {
    const int64_t n = N * K;
    const auto st = (hipStream_t) stream_;
    if (!grow_u16_gfx906(tc_w_, tc_w_elems_, 2 * n, st)) return false;
    pack_bf16_pair_f16<<<(2 * n + 255) / 256, 256, 0, st>>>(a, b, reinterpret_cast<__half*>(tc_w_), n);
    // Keep the original tuned N-row products. A single 2*N GEMM changes the FP16
    // accumulation, and the same solution in strided-batched mode was slower on MI50.
    f16_raw_impl(X, tc_w_, Y, T, N, K, 4 * N);
    f16_raw_impl(X, tc_w_ + n, Y + 2 * N, T, N, K, 4 * N);
    return true;
}

bool Projection::hc_up_fp16_inputs(const uint16_t*& X, const uint16_t*& W, int64_t T, int64_t D, int64_t LR) {
    const auto st = (hipStream_t) stream_;
    // The native projection can fill scratch_ from its side stream before this queued HC read finishes.
    // Keep the converted HC operands in the compute stream's private conversion buffers.
    if (!grow_u16_gfx906(tc_w_, tc_w_elems_, D * LR, st) ||
        !grow_u16_gfx906(tc_x_, tc_x_elems_, T * LR, st)) return false;
    bf16_to_f16_rows<<<1024, 256, 0, st>>>(W, reinterpret_cast<__half*>(tc_w_), D * LR);
    W = tc_w_;
    const unsigned b = (unsigned) std::min<int64_t>(1024, (T * LR + 255) / 256);
    bf16_to_f16_rows<<<b, 256, 0, st>>>(X, reinterpret_cast<__half*>(tc_x_), T * LR);
    X = tc_x_;
    return true;
}

bool Projection::hc_up_fp16_out(const uint16_t* X, const uint16_t* W, uint16_t* Y, int64_t T, int64_t D, int64_t LR, int64_t ldc) {
    if (!hc_up_fp16_inputs(X, W, T, D, LR)) return false;
    hc_fp16_out(X, W, Y, T, D, LR, ldc, half_output_accumulator_ == ops::Accumulator::f16);
    return true;
}

namespace {
constexpr int kInjectTokens = 4;
constexpr int kInjectWaves = 4;

// One wave reuses each vector of weights for four tokens. The N=4 product
// needs no work outside these columns and writes the consumer's final layout.
__global__ void hc_inject_dot2_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                     float* __restrict__ y, int64_t rows, int k) {
    const int lane = threadIdx.x % 64;
    const int64_t first = (int64_t(blockIdx.x) * kInjectWaves + threadIdx.x / 64) * kInjectTokens;
    if (first >= rows) return;
    float sums[kInjectTokens][4]{};
    for (int i = lane * 8; i < k; i += 64 * 8) {
        uint4 a[kInjectTokens];
#pragma unroll
        for (int t = 0; t < kInjectTokens; ++t) {
            const int64_t row = first + t;
            a[t] = row < rows ? *reinterpret_cast<const uint4*>(x + row * k + i) : uint4{};
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 b = *reinterpret_cast<const uint4*>(w + c * k + i);
#pragma unroll
            for (int t = 0; t < kInjectTokens; ++t) {
                float s = gfx906::fdot2(a[t].x, b.x, sums[t][c]);
                s = gfx906::fdot2(a[t].y, b.y, s);
                s = gfx906::fdot2(a[t].z, b.z, s);
                sums[t][c] = gfx906::fdot2(a[t].w, b.w, s);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kInjectTokens; ++t) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float s = sums[t][c];
#pragma unroll
            for (int offset = 32; offset > 0; offset /= 2) s += __shfl_down(s, offset, 64);
            // Preserve the half-output boundary before gr_write, but accumulate in FP32.
            if (lane == 0 && first + t < rows) y[(first + t) * 4 + c] = __half2float(__float2half_rn(s));
        }
    }
}
}  // namespace

void Projection::hc_inject(const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t k, bool x_f16) {
    if (t <= 0 || k <= 0 || k % 512 || (x_f16 && reinterpret_cast<uintptr_t>(x) % 16))
        throw std::invalid_argument("invalid Prefill HC inject shape or alignment");
    const auto st = static_cast<hipStream_t>(stream_);
    // Do not borrow GGUF scratch; the side stream can already be filling it.
    if (!grow_u16_gfx906(tc_w_, tc_w_elems_, 4 * k, st))
        throw std::runtime_error("cannot allocate Prefill HC inject weight conversion buffer");
    bf16_to_f16_rows<<<(4 * k + 255) / 256, 256, 0, st>>>(w, reinterpret_cast<__half*>(tc_w_), 4 * k);
    // Short image chunks can enter Prefill with BF16 normalized rows. Convert
    // only the inject operand without changing the shared normalization image.
    if (!x_f16) {
        if (!grow_u16_gfx906(tc_x_, tc_x_elems_, t * k, st))
            throw std::runtime_error("cannot allocate Prefill HC inject activation conversion buffer");
        const auto blocks = std::min<int64_t>(1024, (t * k + 255) / 256);
        bf16_to_f16_rows<<<blocks, 256, 0, st>>>(x, reinterpret_cast<__half*>(tc_x_), t * k);
        x = tc_x_;
    }
    constexpr int rows_per_block = kInjectTokens * kInjectWaves;
    hc_inject_dot2_kernel<<<(t + rows_per_block - 1) / rows_per_block, 64 * kInjectWaves, 0, st>>>(x, tc_w_, y, t, k);
}

void Projection::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    f16_impl(X, W, Y, T, N, K, ldy, beta, false);
}

void Projection::f16_impl(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                    float beta, bool keep_f32) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (beta == 0.0f && !keep_f32 &&
        (gfx906::can_widen_rows_f16_inplace(N, ldy, Y) || (N >= 4 && ldy >= N))) {
        const auto output = ops::half_in_float_rows({Y, T, N, ldy});
        backend::hip::launch_half(rocblas_state_, static_cast<hipblasHandle_t>(handle_), static_cast<hipStream_t>(stream_),
                                 {{X, T, K, K}, {W, N, K, K}, output, half_output_accumulator_});
        gfx906::launch_widen_rows_f16_inplace(Y, T, N, ldy, static_cast<hipStream_t>(stream_), 0, nullptr);
        return;
    }
    const float alpha = 1.0f;
    ck(hipblasGemmEx((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    HIP_R_16F, (int) K, X, HIP_R_16F, (int) K, &beta, Y, HIP_R_32F, (int) ldy,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
       "hipblasGemmEx f16");
    if (keep_f32 && beta == 0.0f)
        backend::hip::record_default(rocblas_state_, static_cast<hipStream_t>(stream_),
                                     {{X, T, K, K}, {W, N, K, K}, {Y, T, N, ldy}, ops::Accumulator::f32});
}

static void scratch_dependency(hipError_t status, const char* operation) {
    if (status == hipSuccess) return;
    std::fprintf(stderr, "prefill gemm: %s: %s\n", operation, hipGetErrorString(status));
    std::exit(1);
}

void Projection::acquire_primary_scratch() {
    if (side_scratch_)
        scratch_dependency(hipStreamWaitEvent((hipStream_t) stream_, (hipEvent_t) side_ready_[0], 0),
                           "wait for primary dequant producer");
}

void Projection::release_primary_scratch() {
    if (side_scratch_)
        scratch_dependency(hipEventRecord((hipEvent_t) side_free_[0], (hipStream_t) stream_),
                           "release primary dequant scratch");
}

// A slice borrows the primary slot on the compute stream. A full matrix can be
// produced on the side stream, but only after the previous reader releases it.
template <typename Consume>
void Projection::dequant_rows(int type, const void* blocks, int64_t columns, int64_t inner, Consume consume) {
    const int64_t capacity = scratch_elems_ / inner;
    if (capacity <= 0) {
        std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) inner);
        std::exit(1);
    }
    if (columns > capacity) {
        acquire_primary_scratch();
        for (int64_t first = 0; first < columns; first += capacity) {
            const int64_t count = std::min(columns - first, capacity);
            strata::kernels::dequant_f16(type, blocks, first, count, inner, scratch_, stream_);
            consume(scratch_, first, count, true);
        }
        release_primary_scratch();
    } else if (side_scratch_) {
        const int slot = side_cur_;
        uint16_t* const dst = slot == 0 ? scratch_ : side_scratch_;
        const auto side = (hipStream_t) side_stream_, compute = (hipStream_t) stream_;
        const auto ready = (hipEvent_t) side_ready_[slot], free = (hipEvent_t) side_free_[slot];
        scratch_dependency(hipStreamWaitEvent(side, free, 0), "wait for the last dequant reader");
        strata::kernels::dequant_f16(type, blocks, 0, columns, inner, dst, side_stream_);
        scratch_dependency(hipEventRecord(ready, side), "publish dequant scratch");
        scratch_dependency(hipStreamWaitEvent(compute, ready, 0), "wait for dequant scratch");
        consume(dst, 0, columns, false);
        scratch_dependency(hipEventRecord(free, compute), "release dequant scratch");
        side_cur_ ^= 1;
    } else {
        strata::kernels::dequant_f16(type, blocks, 0, columns, inner, scratch_, stream_);
        consume(scratch_, 0, columns, false);
    }
}

void Projection::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (ldy <= 0) ldy = N;
    dequant_rows(ggml_type, W_blocks, N, K, [&](const uint16_t* weight, int64_t first, int64_t count, bool) {
        f16_impl(X, weight, Y + first, T, count, K, ldy, beta);
    });
}


void Projection::f16_raw_impl(const uint16_t* X, const uint16_t* W, uint16_t* Y_f16, int64_t T, int64_t N, int64_t K, int64_t ldc) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (!ldc) ldc = N;
    half_product(handle_, stream_, rocblas_state_, X, W, Y_f16, T, N, K, ldc, half_output_accumulator_);
}

void Projection::native_f16_out(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y_f16,
                                int64_t T, int64_t N, int64_t K, int64_t ldc) {
    native_f16_out(X, ggml_type, W_blocks, Y_f16, T, N, K, ldc, half_output_accumulator_);
}

void Projection::native_f16_out(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y_f16,
                                int64_t T, int64_t N, int64_t K, int64_t ldc, Accumulator accumulator) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;
    dequant_rows(ggml_type, W_blocks, N, K, [&](const uint16_t* weight, int64_t first, int64_t count, bool sliced) {
        // The slices are not a tuning-table shape, even when their pitch matches another product.
        half_product(handle_, stream_, rocblas_state_, X, weight, Y_f16 + first, T, count, K, ldc, accumulator, !sliced);
    });
}

}  // namespace strata::ops
