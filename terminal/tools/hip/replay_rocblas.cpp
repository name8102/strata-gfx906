// Replay the same half operands with different rocBLAS accumulation and output types.
// Input files contain contiguous little-endian binary16 [T,K] and [N,K] rows.
// LDC is the actual half-element pitch; use 2*N for Strata's in-place widening path.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
void check(rocblas_status status) {
    if (status != rocblas_status_success) throw std::runtime_error("rocBLAS error " + std::to_string(status));
}
struct Device {
    void* ptr = nullptr;
    explicit Device(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
    ~Device() { (void) hipFree(ptr); }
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
    if (argc != 10) {
        std::cerr << "Usage: replay_rocblas T N K LDC MODE SOLUTION X.f16 W.f16 OUT\n"
                     "MODE: default-f16c, tuned-f16c, default-f16o, tuned-f16o, or default-f32-out.\n";
        return 2;
    }
    const int t = std::stoi(argv[1]), n = std::stoi(argv[2]), k = std::stoi(argv[3]), ldc = std::stoi(argv[4]);
    const std::string mode = argv[5];
    const bool tuned = mode == "tuned-f16c" || mode == "tuned-f16o";
    const bool f16 = mode == "tuned-f16c" || mode == "default-f16c", f32_out = mode == "default-f32-out";
    if (t <= 0 || n <= 0 || k <= 0 || ldc < n || (!f16 && !f32_out && !tuned && mode != "default-f16o"))
        throw std::invalid_argument("invalid dimensions or mode");
    const int solution = tuned ? std::stoi(argv[6]) : 0;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::string(prop.gcnArchName).substr(0, 6) != "gfx906") throw std::runtime_error("expected gfx906");
    const size_t element_bytes = f32_out ? 4 : 2;
    Device x(size_t(t) * k * 2), w(size_t(n) * k * 2), y(size_t(t) * ldc * element_bytes);
    load(x, argv[7], size_t(t) * k);
    load(w, argv[8], size_t(n) * k);
    rocblas_handle handle;
    check(rocblas_create_handle(&handle));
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
    call(tuned);
    hipEvent_t start, end;
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
    check(hipEventRecord(start));
    constexpr int repeats = 10;
    for (int i = 0; i < repeats; ++i) call(tuned);
    check(hipEventRecord(end));
    check(hipEventSynchronize(end));
    float ms = 0;
    check(hipEventElapsedTime(&ms, start, end));
    std::cout << mode << ' ' << ms / repeats << " ms\n";
    check(hipEventDestroy(start));
    check(hipEventDestroy(end));
    check(rocblas_destroy_handle(handle));
    std::vector<char> result(size_t(t) * ldc * element_bytes);
    check(hipMemcpy(result.data(), y.ptr, result.size(), hipMemcpyDeviceToHost));
    std::ofstream out(argv[9], std::ios::binary);
    for (int i = 0; i < t; ++i)
        out.write(result.data() + size_t(i) * ldc * element_bytes, size_t(n) * element_bytes);
    if (!out) throw std::runtime_error("cannot write output");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
