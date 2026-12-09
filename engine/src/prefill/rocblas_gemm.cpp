#include "rocblas_gemm.hpp"

#include "rocblas_tuning.hpp"
#include "strata/core/amd_community.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <tuple>
#include <atomic>
#include <stdexcept>

namespace strata::prefill::rocblas_backend {

// The rocBLAS solution table of f16_inplace (STRATA_ROCBLAS_TUNING: a table file, or a directory holding
// <arch>-rocblas-<version>.txt for this card and rocBLAS build; src/prefill/rocblas_tuning.hpp).  rocBLAS's own
// pick for some shapes is up to 6x slower than the best kernel it holds for them (gfx1030: tools/hip/tune_rocblas.cpp).
struct Tuning {
    rocblas_handle handle = nullptr;
    strata::prefill::rocblas_tuning::Table table;
    struct Pick { bool tuned = false; int solution = 0; int refusals = 0; };
    // Refusals of a sliced/offset output must not blacklist a launch with aligned operands.
    std::map<std::tuple<int, int, int, int, bool, unsigned, unsigned, unsigned>, Pick> cache;
    uint64_t tuned_launches = 0;
    uint64_t fallbacks = 0;

    ~Tuning() {
        if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: rocBLAS tuning summary tuned_launches=%llu fallbacks=%llu\n",
                         (unsigned long long) tuned_launches, (unsigned long long) fallbacks);
        }
        if (handle) rocblas_destroy_handle(handle);
    }
};

Tuning* create(hipStream_t stream) {
    const char* path = std::getenv("STRATA_ROCBLAS_TUNING");
    if (!path || !*path) return nullptr;
    auto state = std::make_unique<Tuning>();
    if (rocblas_create_handle(&state->handle) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS handle creation failed; its default kernels run\n");
        return nullptr;
    }
    rocblas_set_stream(state->handle, stream);
    char version[128] = {0};
    if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS version query failed; its default kernels run\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; rocBLAS's default kernels run\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    if (const auto suffix = arch.find(':'); suffix != std::string::npos) arch.resize(suffix);
    std::filesystem::path file(path);
    std::error_code ec;
    if (std::filesystem::is_directory(file, ec)) {
        // the table of this card and this rocBLAS build (its version string, trailing dots dropped)
        std::string tag(version);
        while (!tag.empty() && tag.back() == '.') tag.pop_back();
        file /= arch + "-rocblas-" + tag + ".txt";
    }
    // The community-made tables (strata/core/amd_community.hpp) load only with STRATA_AMD_COMMUNITY_TUNING on (the default).
    if (!strata::amd_community::rocblas_table_allowed(arch, version)) {
        std::fprintf(stderr, "prefill gemm: the rocBLAS table for %s / %s is community-made and STRATA_AMD_COMMUNITY_TUNING=0; "
                             "rocBLAS's default kernels run\n", arch.c_str(), version);
        return nullptr;
    }
    std::string error;
    if (!state->table.load(file.string(), arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s (%s); rocBLAS's default kernels run\n", error.c_str(),
                     file.string().c_str());
        return nullptr;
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
    size_t tuned_rows = 0;
    for (const auto& row : state->table.rows()) tuned_rows += row.tuned ? 1 : 0;
    std::fprintf(stderr, "prefill gemm: rocBLAS tuning enabled (%zu rows, %zu with a solution, %s, rocBLAS %s)\n",
                 state->table.rows().size(), tuned_rows, arch.c_str(), version);
    return state.release();
}

void destroy(Tuning* tuning) { delete tuning; }

static bool verbose() {
    static const bool enabled = std::getenv("STRATA_ROCBLAS_VERBOSE") != nullptr;
    return enabled;
}

static unsigned alignment(const void* ptr) {
    // hipMalloc buffers are at least 256-byte aligned. Preserve smaller alignments of subviews.
    const auto bits = reinterpret_cast<std::uintptr_t>(ptr) | 256u;
    return static_cast<unsigned>(bits & -bits);
}

static void record(const Product& p, const char* path, int solution, int status) {
    if (!verbose()) return;
    std::fprintf(stderr, "prefill gemm: %s %s solution=%d status=%d T=%lld N=%lld K=%lld ldc_f16=%lld\n",
                 path, p.half_accumulator ? "f16c" : "f16o", solution, status,
                 (long long) p.tokens, (long long) p.columns, (long long) p.inner, (long long) p.output_pitch);
}

// A fixture records one actual launch, before the caller can widen or reuse its output.
static void capture(hipStream_t stream, const Product& p, bool tuned, int solution, bool f32_output) {
    static const char* const prefix = std::getenv("STRATA_GEMM_FIXTURE");
    if (!prefix || !*prefix) return;
    static const auto match = [] {
        std::array<long long, 4> dims{};
        const char* text = std::getenv("STRATA_GEMM_FIXTURE_SHAPE");
        char extra = 0;
        if (!text || std::sscanf(text, "%lld,%lld,%lld,%lld%c", &dims[0], &dims[1], &dims[2], &dims[3], &extra) != 4)
            throw std::runtime_error("STRATA_GEMM_FIXTURE_SHAPE must be T,N,K,LDC in physical elements");
        return dims;
    }();
    if (match != std::array<long long, 4>{p.tokens, p.columns, p.inner, p.output_pitch}) return;
    hipStreamCaptureStatus active;
    if (hipStreamIsCapturing(stream, &active) != hipSuccess || active != hipStreamCaptureStatusNone) return;
    static std::atomic_flag captured;
    if (captured.test_and_set()) return;

    const std::string base(prefix);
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
    dump(".x.f16", p.x, p.tokens, p.inner * 2, p.inner * 2);
    dump(".w.f16", p.weight, p.columns, p.inner * 2, p.inner * 2);
    const size_t elem = f32_output ? 4 : 2;
    dump(".y", p.output, p.tokens, p.columns * elem, p.output_pitch * elem);

    char version[128]{};
    (void) rocblas_get_version_string(version, sizeof version);
    const char* mode = f32_output ? "default-f32-out" : p.half_accumulator ?
                       (tuned ? "tuned-f16c" : "default-f16c") : (tuned ? "tuned-f16o" : "default-f16o");
    std::ofstream meta(base + ".json");
    meta << "{\n  \"T\": " << p.tokens << ", \"N\": " << p.columns << ", \"K\": " << p.inner
         << ",\n  \"lda\": " << p.inner << ", \"ldb\": " << p.inner << ", \"ldc\": " << p.output_pitch
         << ",\n  \"alignment_bytes\": {\"x\": " << alignment(p.x) << ", \"weight\": " << alignment(p.weight)
         << ", \"output\": " << alignment(p.output) << "},\n  \"operation\": \"X * W^T\", \"beta\": 0, \"mode\": \"" << mode
         << "\", \"solution\": " << solution << ", \"rocblas\": \"" << version << "\"\n}\n";
    if (!meta) throw std::runtime_error("cannot write GEMM fixture metadata: " + base);
}

void record_default(hipStream_t stream, const Product& product, bool f32_output) {
    if (!f32_output) record(product, "hipblas_default", 0, 0);
    capture(stream, product, false, 0, f32_output);
}

bool try_launch(Tuning* state, hipStream_t stream, const Product& p) {
    const auto [X, W, Y, T, N, K, ldc, f16_compute] = p;
    if (!state || T <= 0 || N <= 0 || K <= 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldc < N || ldc > INT_MAX)
        return false;
    const auto key = std::make_tuple((int) T, (int) N, (int) K, (int) ldc, f16_compute,
                                     alignment(X), alignment(W), alignment(Y));
    auto it = state->cache.find(key);
    if (it == state->cache.end()) {
        Tuning::Pick pick;
        if (const auto* row = state->table.closest((int) N, (int) K, (int) ldc, (int) T, f16_compute); row && row->tuned) {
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
        record(p, "rocblas_solution", it->second.solution, (int) status);
        capture(stream, p, true, it->second.solution, false);
        return true;
    }
    // A refusal writes nothing (the default kernel runs now).  The first one can be rocBLAS still setting up for the
    // kernel (its device workspace: seen as invalid_value once, success after); a solution refused three times is
    // dropped for this shape.
    ++state->fallbacks;
    record(p, "rocblas_refused", it->second.solution, (int) status);
    if (++it->second.refusals >= 3) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused three times (status %d); "
                             "disable it for T=%lld N=%lld K=%lld ldc_f16=%lld\n", it->second.solution,
                     (int) status, (long long) T, (long long) N, (long long) K, (long long) ldc);
        it->second.tuned = false;
    }
    return false;
}

}  // namespace strata::prefill::rocblas_backend
