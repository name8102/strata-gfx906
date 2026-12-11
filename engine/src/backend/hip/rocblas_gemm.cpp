#include "strata/backend/hip/rocblas_gemm.hpp"

#include "rocblas_tuning.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <tuple>
#include <stdexcept>

namespace strata::backend::hip {

struct GemmBinding {
    const GemmDiagnostics* diagnostics;
    int64_t layer = -1;
    rocblas_handle handle = nullptr;
    GemmTuning table;
    struct Pick { bool tuned = false; int solution = 0; int refusals = 0; };
    // Refusals of a sliced/offset output must not blacklist a launch with aligned operands.
    std::map<std::tuple<int, int, int, int, bool, unsigned, unsigned, unsigned>, Pick> cache;
    uint64_t tuned_launches = 0;
    uint64_t fallbacks = 0;

    ~GemmBinding() {
        if (diagnostics->trace) {
            std::fprintf(stderr, "prefill gemm: rocBLAS tuning summary tuned_launches=%llu fallbacks=%llu\n",
                         (unsigned long long) tuned_launches, (unsigned long long) fallbacks);
        }
        if (handle) rocblas_destroy_handle(handle);
    }
};

GemmBinding* bind_gemm(hipStream_t stream, const GemmConfig* config, GemmTuning* retained) {
    if (!config || (config->tuning_table.empty() && !config->diagnostics.trace && config->diagnostics.fixtures.empty()))
        return nullptr;
    auto state = std::make_unique<GemmBinding>();
    state->diagnostics = &config->diagnostics;
    if (config->tuning_table.empty()) return state.release();
    if (rocblas_create_handle(&state->handle) != rocblas_status_success ||
        rocblas_set_stream(state->handle, stream) != rocblas_status_success)
        throw std::runtime_error("cannot bind rocBLAS tuning to the compute stream");
    if (retained && *retained) {
        state->table = *retained;
    } else {
        char version[128] = {0};
        if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success)
            throw std::runtime_error("cannot read rocBLAS version for tuning table");
        const std::string arch = "gfx906";
        std::filesystem::path file(config->tuning_table);
        std::error_code ec;
        if (std::filesystem::is_directory(file, ec)) {
            // the table of this card and this rocBLAS build (its version string, trailing dots dropped)
            std::string tag(version);
            while (!tag.empty() && tag.back() == '.') tag.pop_back();
            file /= arch + "-rocblas-" + tag + ".txt";
        }
        std::string error;
        auto table = std::make_shared<prefill::rocblas_tuning::Table>();
        if (!table->load(file.string(), arch, version, error))
            throw std::runtime_error("rocBLAS tuning table " + file.string() + ": " + error);
        size_t tuned_rows = 0;
        for (const auto& row : table->rows()) tuned_rows += row.tuned ? 1 : 0;
        std::fprintf(stderr, "prefill gemm: rocBLAS tuning enabled (%zu rows, %zu with a solution, %s, rocBLAS %s)\n",
                     table->rows().size(), tuned_rows, arch.c_str(), version);
        state->table = std::move(table);
        if (retained) *retained = state->table;
    }
    // rocBLAS loads its kernel library on the first product through a handle; a solution-index call before that
    // fails (rocblas_status_internal_error) although the index is valid.  One tiny default product opens it.
    {
        uint16_t* tiny = nullptr;
        if (hipMalloc(&tiny, 4 * 64 * 64 * 2) == hipSuccess) {
            const float one = 1.0f, zero = 0.0f;
            (void) rocblas_gemm_ex(state->handle, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &one,
                                   tiny, rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &zero,
                                   tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                                   rocblas_datatype_f16_r, 128, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
#if defined(STRATA_HIP_GFX906)
            {
                const __half h1 = __float2half(1.0f), h0 = __float2half(0.0f);
                (void) rocblas_gemm_ex(state->handle, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &h1,
                                       tiny, rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &h0,
                                       tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                                       rocblas_datatype_f16_r, 128, rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
            }
#endif
            (void) hipStreamSynchronize(stream);
            (void) hipFree(tiny);
        }
    }
    return state.release();
}

void destroy_gemm(GemmBinding* binding) { delete binding; }

void set_gemm_layer(GemmBinding* binding, int64_t layer) {
    if (binding && (binding->diagnostics->trace || !binding->diagnostics->fixtures.empty()))
        binding->layer = layer;
}

static unsigned alignment(const void* ptr) {
    // hipMalloc buffers are at least 256-byte aligned. Preserve smaller alignments of subviews.
    const auto bits = reinterpret_cast<std::uintptr_t>(ptr) | 256u;
    return static_cast<unsigned>(bits & -bits);
}

template<class Output>
static void record(const GemmDiagnostics& diagnostics, const Projection<Output>& p,
                   const char* path, int solution, int status) {
    if (!diagnostics.trace) return;
    const char* mode = std::is_same_v<Output, ops::F32Output> ? "f32-out" :
                       p.accumulator == ops::Accumulator::f16 ? "f16c" : "f16o";
    std::fprintf(stderr, "prefill gemm: %s %s solution=%d status=%d T=%lld N=%lld K=%lld ldc=%lld\n",
                 path, mode, solution, status, (long long) p.y.rows, (long long) p.y.columns,
                 (long long) p.x.columns, (long long) p.y.stride);
}

// Record the actual operands and output before the caller can widen or reuse the storage.
template<class Output>
static void capture(const GemmBinding& binding, hipStream_t stream, const Projection<Output>& p,
                    bool tuned, int solution) {
    const auto& fixtures = binding.diagnostics->fixtures;
    if (fixtures.empty()) return;
    const auto shape = std::array{p.y.rows, p.y.columns, p.x.columns, p.y.stride};
    const auto fixture = std::find_if(fixtures.begin(), fixtures.end(), [&](const auto& f) {
        return !f.captured && f.shape == shape && (f.layer < 0 || f.layer == binding.layer);
    });
    if (fixture == fixtures.end()) return;
    hipStreamCaptureStatus active;
    if (hipStreamIsCapturing(stream, &active) != hipSuccess || active != hipStreamCaptureStatusNone) return;
    const auto& base = fixture->prefix;
    for (const char* suffix : {".x.f16", ".w.f16", ".y", ".json"}) {
        if (std::filesystem::exists(base + suffix)) throw std::runtime_error("GEMM fixture already exists: " + base + suffix);
    }
    const auto dump = [&](const char* suffix, const void* data, size_t rows, size_t row_bytes, size_t pitch_bytes) {
        std::vector<char> host(rows * row_bytes);
        hipError_t status = hipMemcpy2DAsync(host.data(), row_bytes, data, pitch_bytes, row_bytes, rows,
                                            hipMemcpyDeviceToHost, stream);
        if (status == hipSuccess) status = hipStreamSynchronize(stream);
        if (status != hipSuccess) throw std::runtime_error(std::string("GEMM fixture: ") + hipGetErrorString(status));
        std::ofstream file(base + suffix, std::ios::binary);
        if (!file.write(host.data(), static_cast<std::streamsize>(host.size())))
            throw std::runtime_error("cannot write GEMM fixture: " + base + suffix);
    };
    dump(".x.f16", p.x.data, p.x.rows, p.x.columns * 2, p.x.stride * 2);
    dump(".w.f16", p.weight.data, p.weight.rows, p.weight.columns * 2, p.weight.stride * 2);
    constexpr size_t elem = sizeof(typename Output::Scalar);
    dump(".y", p.y.data, p.y.rows, p.y.columns * elem, p.y.stride * elem);

    char version[128]{};
    (void) rocblas_get_version_string(version, sizeof version);
    const char* mode = elem == 4 ? "default-f32-out" : p.accumulator == ops::Accumulator::f16 ?
                       (tuned ? "tuned-f16c" : "default-f16c") : (tuned ? "tuned-f16o" : "default-f16o");
    std::ofstream meta(base + ".json");
    meta << "{\n  \"T\": " << p.y.rows << ", \"N\": " << p.y.columns << ", \"K\": " << p.x.columns
         << ",\n  \"lda\": " << p.weight.stride << ", \"ldb\": " << p.x.stride << ", \"ldc\": " << p.y.stride
         << ",\n  \"alignment_bytes\": {\"x\": " << alignment(p.x.data) << ", \"weight\": " << alignment(p.weight.data)
         << ", \"output\": " << alignment(p.y.data) << "},\n  \"operation\": \"X * W^T\", \"beta\": 0, \"mode\": \"" << mode
         << "\", \"solution\": " << solution << ", \"rocblas\": \"" << version << "\",\n"
         << "  \"phase\": \"prefill\", \"layer\": " << binding.layer << ", \"weight_operand\": \"f16\", "
         << "\"activation_operand\": \"f16\", \"accumulator\": \""
         << (p.accumulator == ops::Accumulator::f16 ? "f16" : "f32") << "\", \"output\": \""
         << (elem == 4 ? "f32" : "f16") << "\"\n}\n";
    if (!meta) throw std::runtime_error("cannot write GEMM fixture metadata: " + base);
    fixture->captured = true;
}

void record_default(GemmBinding* binding, hipStream_t stream, const FloatProjection& product) {
    if (!binding) return;
    record(*binding->diagnostics, product, "hipblas_default", 0, 0);
    capture(*binding, stream, product, false, 0);
}

static bool try_solution(GemmBinding* state, hipStream_t stream, const HalfProjection& p) {
    if (!state || !state->handle) return false;
    const auto [Y, T, N, ldc] = p.y;
    const auto [X, x_rows, K, ldx] = p.x;
    const auto [W, w_rows, w_columns, ldw] = p.weight;
    const bool f16_compute = p.accumulator == ops::Accumulator::f16;
    // V1/V2 tuning tables only describe compact input and weight rows.
    if (x_rows != T || w_rows != N || w_columns != K || ldx != K || ldw != K ||
        T <= 0 || N <= 0 || K <= 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldc < N || ldc > INT_MAX)
        return false;
    const auto key = std::make_tuple((int) T, (int) N, (int) K, (int) ldc, f16_compute,
                                     alignment(X), alignment(W), alignment(Y));
    auto it = state->cache.find(key);
    if (it == state->cache.end()) {
        GemmBinding::Pick pick;
        if (const auto* row = state->table->closest((int) N, (int) K, (int) ldc, (int) T, f16_compute); row && row->tuned) {
            pick.tuned = true;
            pick.solution = row->solution;
        }
        it = state->cache.emplace(key, pick).first;
    }
    if (!it->second.tuned) return false;
    rocblas_status status = rocblas_status_internal_error;
    const int ldc_h = (int) ldc;
    if (f16_compute) {
        const __half h1 = __float2half(1.0f), h0 = __float2half(0.0f);
        status = rocblas_gemm_ex(
            state->handle, rocblas_operation_transpose, rocblas_operation_none, (int) N, (int) T, (int) K, &h1, W,
            rocblas_datatype_f16_r, (int) K, X, rocblas_datatype_f16_r, (int) K, &h0, Y, rocblas_datatype_f16_r,
            ldc_h, Y, rocblas_datatype_f16_r, ldc_h, rocblas_datatype_f16_r,
            rocblas_gemm_algo_solution_index, it->second.solution, 0);
    } else {
        const float one = 1.0f, zero = 0.0f;
        status = rocblas_gemm_ex(
            state->handle, rocblas_operation_transpose, rocblas_operation_none, (int) N, (int) T, (int) K, &one, W,
            rocblas_datatype_f16_r, (int) K, X, rocblas_datatype_f16_r, (int) K, &zero, Y, rocblas_datatype_f16_r,
            ldc_h, Y, rocblas_datatype_f16_r, ldc_h, rocblas_datatype_f32_r,
            rocblas_gemm_algo_solution_index, it->second.solution, 0);
    }
    if (status == rocblas_status_success) {
        ++state->tuned_launches;
        record(*state->diagnostics, p, "rocblas_solution", it->second.solution, (int) status);
        capture(*state, stream, p, true, it->second.solution);
        return true;
    }
    // A refusal writes nothing (the default kernel runs now).  The first one can be rocBLAS still setting up for the
    // kernel (its device workspace: seen as invalid_value once, success after); a solution refused three times is
    // dropped for this shape.
    ++state->fallbacks;
    record(*state->diagnostics, p, "rocblas_refused", it->second.solution, (int) status);
    if (++it->second.refusals >= 3) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused three times (status %d); "
                             "disable it for T=%lld N=%lld K=%lld ldc_f16=%lld\n", it->second.solution,
                     (int) status, (long long) T, (long long) N, (long long) K, (long long) ldc);
        it->second.tuned = false;
    }
    return false;
}

void launch_half(GemmBinding* binding, hipblasHandle_t handle, hipStream_t stream,
                 const HalfProjection& p, bool allow_solution) {
    if (allow_solution && try_solution(binding, stream, p)) return;
    const bool half = p.accumulator == ops::Accumulator::f16;
    const __half half_one = __float2half(1.0f), half_zero = __float2half(0.0f);
    const float one = 1.0f, zero = 0.0f;
    const void* alpha = half ? static_cast<const void*>(&half_one) : &one;
    const void* beta = half ? static_cast<const void*>(&half_zero) : &zero;
    const auto status = hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, p.y.columns, p.y.rows,
                                    p.x.columns, alpha, p.weight.data, HIP_R_16F, p.weight.stride,
                                    p.x.data, HIP_R_16F, p.x.stride, beta, p.y.data, HIP_R_16F,
                                    p.y.stride, half ? HIPBLAS_COMPUTE_16F : HIPBLAS_COMPUTE_32F,
                                    HIPBLAS_GEMM_DEFAULT);
    if (status != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipblasGemmEx FP16 output: status " + std::to_string(status));
    if (binding) {
        record(*binding->diagnostics, p, "hipblas_default", 0, 0);
        capture(*binding, stream, p, false, 0);
    }
}

}  // namespace strata::backend::hip
