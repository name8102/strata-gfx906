// src/prefill/gemm_dequant_side_parity.cu - STRATA_DEQUANT_SIDE: Gemm::native with the dense-weight dequant on a side
// stream into two scratches (Gemm::set_dequant_side) against the serial form, bitwise (GPU, synthetic, no model).
//
// A run of dense projections (Q4_K and Q6_K weights of the engine's shapes, one of them larger than the scratch so it takes
// the sliced path, which keeps the serial form) is executed twice from the same inputs: once serially, once with the side
// stream.  Every output must be identical bit for bit.  Also a run with a long queue of compute work ahead of each GEMM, so
// the side dequant really overlaps it.  Exit 77 without a CUDA device.
#include "strata/ops/projection.hpp"
#include "strata/kernels/dequant_bf16.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__HIPCC__) && defined(STRATA_HIP_GFX906)
#include <hipblas/hipblas.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
__global__ void fill_f16(__half* p, int64_t n, unsigned seed, float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = (unsigned) i * 2654435761u + seed;
    x ^= x >> 16; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    p[i] = __float2half(((float) (x & 0xffff) / 32768.0f - 1.0f) * scale);
}
// busy work on the compute stream ahead of a GEMM
__global__ void spin(float* p, int64_t n, int iters) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = p[i];
    for (int k = 0; k < iters; ++k) v = v * 1.0000001f + 1e-7f;
    p[i] = v;
}
bool ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
struct Weight { int type, bytes_per_block; int at[2]; int64_t N, K; void* dev = nullptr; };

#if defined(__HIPCC__) && defined(STRATA_HIP_GFX906)
int router_output_precision() {
    cudaDeviceProp prop{};
    if (!ok(cudaGetDeviceProperties(&prop, 0), "device properties")) return 1;
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) != 0) return 77;
    constexpr int T = 17, N = 256, K = 2048, LD = N + 16;
    std::vector<uint16_t> x(T * K), w(N * K);
    std::vector<float> got(T * LD, -1.0f);
    for (int i = 0; i < T; ++i) {
        x[i * K] = 0x3c00;       // FP16 1
        x[i * K + K - 1] = 0x0c00; // FP16 2^-12, below half an FP16 ULP at 1
    }
    for (int j = 0; j < N; ++j) w[j * K] = w[j * K + K - 1] = 0x3f80; // BF16 1
    uint16_t *dx = nullptr, *dw = nullptr;
    float* dy = nullptr;
    if (!ok(cudaMalloc((void**) &dx, x.size() * 2), "router X") ||
        !ok(cudaMalloc((void**) &dw, w.size() * 2), "router W") ||
        !ok(cudaMalloc((void**) &dy, got.size() * 4), "router Y") ||
        !ok(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "copy X") ||
        !ok(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "copy W")) return 1;
    strata::ops::Projection gemm;
    std::string err;
    if (!gemm.init(nullptr, N * K, err) || !gemm.f16_raw_capable()) {
        std::printf("FAIL: requires gfx906 raw FP16 output: %s\n", err.c_str());
        return 1;
    }
    for (bool keep_f32 : {false, true}) {
        std::fill(got.begin(), got.end(), -1.0f);
        if (!ok(cudaMemcpy(dy, got.data(), got.size() * 4, cudaMemcpyHostToDevice), "initialize Y")) return 1;
        gemm.bf16(dx, dw, dy, T, N, K, LD, 0.0f, 0, true, keep_f32);
        if (!ok(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "read Y")) return 1;
        for (int i = 0; i < T; ++i) for (int j = 0; j < LD; ++j) {
            const float expected = j >= N ? -1.0f : keep_f32 ? 1.0f + 0x1p-12f : 1.0f;
            if (got[i * LD + j] != expected) {
                std::printf("FAIL: keep_f32=%d at [%d,%d], got %a expected %a\n", keep_f32, i, j, got[i * LD + j], expected);
                return 1;
            }
        }
    }
    (void) cudaFree(dx);
    (void) cudaFree(dw);
    (void) cudaFree(dy);
    std::puts("gfx906 router accumulator and FP32 output: OK");
    return 0;
}

int raw_sliced_precision(const char* mode) {
    constexpr int T = 17, N = 129, K = 2048, LDC = 136, CAPACITY = 96;
    constexpr int Q8_0 = 8, BLOCK_BYTES = 34;
    constexpr uint16_t sentinel = 0x7bff;
    const bool half_accum = std::strcmp(mode, "f16") == 0;
    if (!half_accum && std::strcmp(mode, "f32") != 0) return 2;
    std::mt19937 rng(42);
    std::vector<uint8_t> blocks(N * (K / 32) * BLOCK_BYTES);
    for (size_t i = 0; i < blocks.size(); i += BLOCK_BYTES) {
        const uint16_t scale = 0x2000;  // 2^-7
        std::memcpy(blocks.data() + i, &scale, sizeof scale);
        for (size_t q = 2; q < BLOCK_BYTES; ++q) blocks[i + q] = uint8_t(rng() % 255 - 127);
    }
    void* dw = nullptr;
    uint16_t *x = nullptr, *expanded = nullptr, *side = nullptr, *y = nullptr, *reference = nullptr;
    cudaStream_t stream = nullptr;
    if (!ok(cudaStreamCreate(&stream), "stream") ||
        !ok(cudaMalloc(&dw, blocks.size()), "Q8_0 weights") ||
        !ok(cudaMalloc(&x, T * K * 2), "input") ||
        !ok(cudaMalloc(&expanded, CAPACITY * K * 2), "reference conversion") ||
        !ok(cudaMalloc(&side, CAPACITY * K * 2), "side scratch") ||
        !ok(cudaMalloc(&y, T * LDC * 2), "output") ||
        !ok(cudaMalloc(&reference, T * LDC * 2), "reference output") ||
        !ok(cudaMemcpy(dw, blocks.data(), blocks.size(), cudaMemcpyHostToDevice), "copy weights")) return 1;
    std::vector<uint16_t> got(T * LDC), expected(T * LDC, sentinel);
    if (!ok(cudaMemcpy(y, expected.data(), expected.size() * 2, cudaMemcpyHostToDevice), "output padding") ||
        !ok(cudaMemcpy(reference, expected.data(), expected.size() * 2, cudaMemcpyHostToDevice), "reference padding")) return 1;
    fill_f16<<<(T * K + 255) / 256, 256, 0, stream>>>((__half*) x, T * K, 17u, 1.0f);
    {
        using strata::ops::Accumulator;
        strata::ops::Projection gemm(nullptr, half_accum ? Accumulator::f16 : Accumulator::f32);
        std::string err;
        if (!gemm.init(stream, CAPACITY * K, err) || !gemm.set_dequant_side(side, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        // First fill and read the primary slot on the side-stream path, then borrow it for slices.
        gemm.native_f16_out(x, Q8_0, dw, y, T, CAPACITY, K, LDC);
        gemm.native_f16_out(x, Q8_0, dw, y, T, N, K, LDC);
        hipblasHandle_t blas = nullptr;
        if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS ||
            hipblasSetStream(blas, stream) != HIPBLAS_STATUS_SUCCESS) return 1;
        const uint16_t one_h = 0x3c00, zero_h = 0;
        const float one = 1.0f, zero = 0.0f;
        const void* alpha = half_accum ? static_cast<const void*>(&one_h) : &one;
        const void* beta = half_accum ? static_cast<const void*>(&zero_h) : &zero;
        for (int first = 0; first < N; first += CAPACITY) {
            const int nn = std::min(CAPACITY, N - first);
            strata::kernels::dequant_f16(Q8_0, dw, first, nn, K, expanded, stream);
            if (hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, nn, T, K, alpha, expanded, HIP_R_16F, K,
                             x, HIP_R_16F, K, beta, reference + first, HIP_R_16F, LDC,
                             half_accum ? HIPBLAS_COMPUTE_16F : HIPBLAS_COMPUTE_32F,
                             HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) return 1;
        }
        if (!ok(cudaStreamSynchronize(stream), "sliced projections") ||
            !ok(cudaMemcpy(got.data(), y, got.size() * 2, cudaMemcpyDeviceToHost), "read output") ||
            !ok(cudaMemcpy(expected.data(), reference, expected.size() * 2, cudaMemcpyDeviceToHost), "read reference")) return 1;
        (void) hipblasDestroy(blas);
    }
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < LDC; ++j) {
            if (got[t * LDC + j] != (j < N ? expected[t * LDC + j] : sentinel)) {
                std::fprintf(stderr, "raw FP16 slices differ at [%d,%d] with accumulator mode %s\n", t, j, mode);
                return 1;
            }
        }
    }
    for (void* buffer : {dw, (void*) x, (void*) expanded, (void*) side, (void*) y, (void*) reference}) (void) cudaFree(buffer);
    (void) cudaStreamDestroy(stream);
    return 0;
}
#endif
}  // namespace

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
#if defined(__HIPCC__) && defined(STRATA_HIP_GFX906)
    if (argc == 2 && std::strcmp(argv[1], "--gfx906-router-f32") == 0) return router_output_precision();
    if (argc == 3 && std::strcmp(argv[1], "--gfx906-raw-sliced") == 0) return raw_sliced_precision(argv[2]);
#endif
    cudaStream_t st = nullptr;
    if (!ok(cudaStreamCreate(&st), "stream")) return 1;
    const int64_t T = 512;
    const int64_t scratch_elems = 2560LL * 4096;   // 6144 x 2560 does not fit: the sliced path
    strata::ops::Projection gemm;
    std::string err;
    if (!gemm.init(st, scratch_elems, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    uint16_t* scratch2 = nullptr;
    if (!ok(cudaMalloc((void**) &scratch2, (size_t) scratch_elems * 2), "scratch2")) return 1;

    std::vector<Weight> ws = {
        {12, 144, {0, 2}, 10240, 2560}, {14, 210, {208, -1}, 2560, 6144}, {12, 144, {0, 2}, 6144, 2560},
        {14, 210, {208, -1}, 3072, 2560}, {12, 144, {0, 2}, 2560, 4096}, {13, 176, {0, 2}, 2560, 2560},
        {12, 144, {0, 2}, 512, 2560},    {14, 210, {208, -1}, 12288, 2560},
    };
    std::mt19937 rng(20261026u);
    for (Weight& w : ws) {
        const size_t blocks = (size_t) (w.N * w.K / 256), bytes = blocks * (size_t) w.bytes_per_block;
        std::vector<uint8_t> h(bytes);
        for (auto& b : h) b = (uint8_t) (rng() & 0xff);
        for (size_t k = 0; k < blocks; ++k)
            for (int at : w.at)
                if (at >= 0) { const uint16_t v = sane_half(rng); std::memcpy(&h[k * (size_t) w.bytes_per_block + (size_t) at], &v, 2); }
        if (!ok(cudaMalloc(&w.dev, bytes), "W") || !ok(cudaMemcpy(w.dev, h.data(), bytes, cudaMemcpyHostToDevice), "W copy")) return 1;
    }
    int64_t max_k = 0, max_n = 0;
    for (const Weight& w : ws) { max_k = std::max(max_k, w.K); max_n = std::max(max_n, w.N); }
    uint16_t* X = nullptr;
    float *busy = nullptr, *Y[2] = {nullptr, nullptr};
    const int64_t busy_n = 1 << 22;
    if (!ok(cudaMalloc((void**) &X, (size_t) T * max_k * 2), "X") || !ok(cudaMalloc((void**) &busy, (size_t) busy_n * 4), "busy") ||
        !ok(cudaMalloc((void**) &Y[0], (size_t) T * max_n * 4 * ws.size()), "Y0") ||
        !ok(cudaMalloc((void**) &Y[1], (size_t) T * max_n * 4 * ws.size()), "Y1"))
        return 1;
    fill_f16<<<(unsigned) ((T * max_k + 255) / 256), 256, 0, st>>>((__half*) X, T * max_k, 17u, 2.0f);
    cudaMemset(busy, 0, (size_t) busy_n * 4);
    if (!ok(cudaStreamSynchronize(st), "fill")) return 1;

    int bad = 0;
    for (int busy_iters : {0, 20000}) {
        for (int side = 0; side < 2; ++side) {
            std::string e2;
            if (!gemm.set_dequant_side(side ? scratch2 : nullptr, e2)) { std::printf("FAIL: set_dequant_side: %s\n", e2.c_str()); return 1; }
            cudaMemset(Y[side], 0xff, (size_t) T * max_n * 4 * ws.size());
            for (int round = 0; round < 3; ++round)   // the scratch parity of the second round differs from the first
                for (size_t i = 0; i < ws.size(); ++i) {
                    if (busy_iters) spin<<<(unsigned) ((busy_n + 255) / 256), 256, 0, st>>>(busy, busy_n, busy_iters);
                    gemm.native(X, ws[i].type, ws[i].dev, Y[side] + (size_t) i * T * max_n, T, ws[i].N, ws[i].K, max_n, 0.0f);
                }
            if (!ok(cudaStreamSynchronize(st), "run") || !ok(cudaDeviceSynchronize(), "device")) return 1;
        }
        std::vector<uint8_t> a((size_t) T * max_n * 4 * ws.size()), b(a.size());
        cudaMemcpy(a.data(), Y[0], a.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), Y[1], b.size(), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < ws.size(); ++i) {
            // the written part of the output: T rows of N floats at stride max_n
            long long diff = 0;
            for (int64_t r = 0; r < T; ++r)
                if (std::memcmp(&a[((size_t) i * T * max_n + (size_t) r * max_n) * 4], &b[((size_t) i * T * max_n + (size_t) r * max_n) * 4],
                                (size_t) ws[i].N * 4) != 0)
                    ++diff;
            const bool sliced = ws[i].N * ws[i].K > scratch_elems;
            std::printf("  busy %-6d type %2d N %5lld K %4lld%s: %s\n", busy_iters, ws[i].type, (long long) ws[i].N, (long long) ws[i].K,
                        sliced ? " (sliced)" : "", diff ? "*** DIFFERS ***" : "bitwise equal");
            if (diff) ++bad;
        }
    }
    gemm.set_dequant_side(nullptr, err);
    std::printf("gemm_dequant_side_parity: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
