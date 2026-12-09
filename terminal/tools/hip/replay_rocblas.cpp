// Replay the same half operands with different rocBLAS accumulation and output types.
// Input files contain contiguous little-endian binary16 [T,K] and [N,K] rows.
// LDC is in elements of the GEMM output type, not that of any later conversion.
#include "gfx906_kit/gemm/bf16_compat.cuh"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// The compact half image cannot alias a float image: a widened row would
// overwrite the next block's input. Convert every element into a separate image.
__global__ void widen_compact(const __half2* src, float2* dst, int64_t pairs) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < pairs; i += int64_t(gridDim.x) * blockDim.x)
        dst[i] = __half22float2(src[i]);
}

void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
void check(rocblas_status status) {
    if (status != rocblas_status_success) throw std::runtime_error("rocBLAS error " + std::to_string(status));
}
struct Device {
    void* ptr = nullptr;
    explicit Device(size_t bytes) { if (bytes) check(hipMalloc(&ptr, bytes)); }
    ~Device() { if (ptr) (void) hipFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
void load(Device& dev, const char* path, size_t n) {
    std::vector<uint16_t> bits(n);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(bits.data()), n * sizeof(uint16_t)) || in.peek() != EOF)
        throw std::runtime_error(std::string("unexpected input size: ") + path);
    check(hipMemcpy(dev.ptr, bits.data(), n * sizeof(uint16_t), hipMemcpyHostToDevice));
}
}

int main(int argc, char** argv) try {
    if (argc != 10 && argc != 11) {
        std::cerr << "Usage: replay_rocblas T N K LDC MODE SOLUTION X.f16 W.f16 OUT [inplace|compact]\n"
                     "MODE: default-f16c, tuned-f16c, default-f16o, tuned-f16o, or default-f32-out.\n"
                     "Optional epilogue: time GEMM + full conversion, and save FP32 output.\n";
        return 2;
    }
    const int t = std::stoi(argv[1]), n = std::stoi(argv[2]), k = std::stoi(argv[3]), ldc = std::stoi(argv[4]);
    const std::string mode = argv[5];
    const bool tuned = mode == "tuned-f16c" || mode == "tuned-f16o";
    const bool f16 = mode == "tuned-f16c" || mode == "default-f16c", f32_out = mode == "default-f32-out";
    if (t <= 0 || n <= 0 || k <= 0 || ldc < n || (!f16 && !f32_out && !tuned && mode != "default-f16o"))
        throw std::invalid_argument("invalid dimensions or mode");
    const std::string conversion = argc == 11 ? argv[10] : "";
    const bool inplace = conversion == "inplace", compact = conversion == "compact";
    if (!conversion.empty() && (f32_out || (inplace ? ldc != 2LL * n : !(compact && ldc == n && n % 2 == 0))))
        throw std::invalid_argument("invalid half output pitch for conversion");
    const int solution = tuned ? std::stoi(argv[6]) : 0;
    int device;
    hipDeviceProp_t prop{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&prop, device));
    if (std::string(prop.gcnArchName).substr(0, 6) != "gfx906") throw std::runtime_error("expected gfx906");
    const size_t element_bytes = f32_out ? 4 : 2;
    Device x(size_t(t) * k * 2), w(size_t(n) * k * 2), y(size_t(t) * ldc * element_bytes);
    Device widened(compact ? size_t(t) * n * 4 : 0);
    load(x, argv[7], size_t(t) * k);
    load(w, argv[8], size_t(n) * k);
    rocblas_handle handle;
    check(rocblas_create_handle(&handle));
    char version[128]{};
    check(rocblas_get_version_string(version, sizeof version));
    std::cerr << "rocblas=" << version << '\n';
    const uint16_t one_h = 0x3c00, zero_h = 0;
    const float one = 1, zero = 0;
    const void* alpha = f16 ? static_cast<const void*>(&one_h) : &one;
    const void* beta = f16 ? static_cast<const void*>(&zero_h) : &zero;
    const auto half = rocblas_datatype_f16_r;
    const auto output_type = f32_out ? rocblas_datatype_f32_r : half;
    const auto call = [&](bool use_solution) {
        check(rocblas_gemm_ex(handle, rocblas_operation_transpose, rocblas_operation_none, n, t, k, alpha,
                              w.ptr, half, k, x.ptr, half, k, beta, y.ptr, output_type, ldc, y.ptr, output_type, ldc,
                              f16 ? half : rocblas_datatype_f32_r,
                              use_solution ? rocblas_gemm_algo_solution_index : rocblas_gemm_algo_standard,
                              use_solution ? solution : 0, 0));
    };
    // Prime the handle's lazy library before asking for a solution by index, as the engine does.
    if (tuned) {
        call(false);
        check(hipDeviceSynchronize());
    }
    const auto epilogue = [&] {
        if (inplace) {
            gfx906::launch_widen_rows_f16_inplace(static_cast<float*>(y.ptr), t, n, n, nullptr);
        } else {
            const int64_t pairs = int64_t(t) * n / 2;
            const unsigned blocks = std::min<int64_t>(4096, (pairs + 255) / 256);
            widen_compact<<<blocks, 256>>>(static_cast<const __half2*>(y.ptr), static_cast<float2*>(widened.ptr), pairs);
        }
        check(hipGetLastError());
    };
    hipEvent_t start, end;
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
    const auto measure = [&](bool with_epilogue) {
        const auto run = [&] {
            call(tuned);
            if (with_epilogue) epilogue();
        };
        run();
        check(hipEventRecord(start));
        constexpr int repeats = 10;
        for (int i = 0; i < repeats; ++i) run();
        check(hipEventRecord(end));
        check(hipEventSynchronize(end));
        float ms = 0;
        check(hipEventElapsedTime(&ms, start, end));
        return ms / repeats;
    };
    std::cout << mode << ' ' << measure(false) << " ms\n";
    const bool convert = inplace || compact;
    std::vector<__half> half_output;
    if (convert) {
        std::cout << "gemm+" << conversion << ' ' << measure(true) << " ms\n";
        // Check the conversion against the same launch, not a second GEMM reduction.
        call(tuned);
        half_output.resize(size_t(t) * n);
        const size_t half_row_bytes = size_t(n) * 2;
        check(hipMemcpy2D(half_output.data(), half_row_bytes, y.ptr, size_t(ldc) * 2,
                          half_row_bytes, t, hipMemcpyDeviceToHost));
        epilogue();
        check(hipDeviceSynchronize());
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(end));
    check(rocblas_destroy_handle(handle));
    const size_t row_bytes = size_t(n) * (convert ? 4 : element_bytes);
    const size_t pitch_bytes = convert ? row_bytes : size_t(ldc) * element_bytes;
    std::vector<char> result(size_t(t) * row_bytes);
    check(hipMemcpy2D(result.data(), row_bytes, compact ? widened.ptr : y.ptr, pitch_bytes,
                      row_bytes, t, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < half_output.size(); ++i) {
        float value;
        std::memcpy(&value, result.data() + i * sizeof(value), sizeof(value));
        if (value != __half2float(half_output[i]))
            throw std::runtime_error("full conversion differs from the replayed half result");
    }
    std::ofstream out(argv[9], std::ios::binary);
    out.write(result.data(), static_cast<std::streamsize>(result.size()));
    if (!out) throw std::runtime_error("cannot write output");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
