// Time the complete Prefill inject projection on the operands of a captured GEMM.
#include "strata/backend/hip/rocblas_gemm.hpp"
#include "strata/ops/projection.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

struct Device {
    void* data;
    explicit Device(size_t bytes) { check(hipMalloc(&data, bytes)); }
    ~Device() { (void)hipFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

std::vector<uint16_t> load(const std::string& path, size_t count) {
    std::vector<uint16_t> bits(count);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(bits.data()), count * sizeof(uint16_t)) || in.peek() != EOF)
        throw std::runtime_error("unexpected fixture size: " + path);
    return bits;
}

float widen(uint16_t bits) { return static_cast<float>(std::bit_cast<_Float16>(bits)); }

uint16_t restore_bf16(uint16_t half_bits) {
    const float value = widen(half_bits);
    const auto bits = std::bit_cast<uint32_t>(value);
    if (!std::isfinite(value) || (bits & 0xffffu)) throw std::runtime_error("fixture value is not reversible to BF16");
    return bits >> 16;
}

double gain(double inject) { return 2.0 / (1.0 + std::exp(-inject / 4.0)); }

struct Error {
    double squared = 0, exact_squared = 0, max_abs = 0;
    void add(double expected, double got) {
        if (!std::isfinite(got) || !std::isfinite(expected)) throw std::runtime_error("non-finite projection");
        const auto err = std::abs(got - expected);
        squared += err * err;
        exact_squared += expected * expected;
        max_abs = std::max(max_abs, err);
    }
    void print() const {
        std::cout << "{\"relative_l2\":" << std::sqrt(squared / exact_squared) << ",\"max_abs\":" << max_abs << '}';
    }
};
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 5 && argc != 6)
        throw std::invalid_argument("usage: replay_hc_inject FIXTURE_PREFIX T K TUNING_TABLE [ROWS<=T]");
    const std::string fixture = argv[1];
    const int t = std::stoi(argv[2]), k = std::stoi(argv[3]), rows = argc == 6 ? std::stoi(argv[5]) : t;
    if (rows <= 64 || rows > t || k <= 0 || k % 512 != 0) throw std::invalid_argument("invalid shape");
    const auto x = load(fixture + ".x.f16", size_t(t) * k);
    const auto w = load(fixture + ".w.f16", size_t(4) * k);
    constexpr int repeats = 12;
    std::vector<uint16_t> w_bf16(w.size());
    std::transform(w.begin(), w.end(), w_bf16.begin(), restore_bf16);
    Device dx(size_t(rows) * k * 2), dw(w.size() * 2), dy(size_t(rows) * 4 * sizeof(float));
    check(hipMemcpy(dx.data, x.data(), size_t(rows) * k * 2, hipMemcpyHostToDevice));
    check(hipMemcpy(dw.data, w_bf16.data(), w.size() * 2, hipMemcpyHostToDevice));
    strata::backend::hip::GemmConfig config{argv[4], {}};
    using strata::backend::hip::destroy_gemm;
    const std::unique_ptr<strata::backend::hip::GemmBinding, decltype(&destroy_gemm)> binding(
        strata::backend::hip::bind_gemm(nullptr, &config), destroy_gemm);
    strata::ops::Projection gemm(binding.get());
    std::string error;
    if (!gemm.init(nullptr, 0, error)) throw std::runtime_error(error);
    const auto* xx = static_cast<const uint16_t*>(dx.data);
    const auto* ww = static_cast<const uint16_t*>(dw.data);
    auto* yy = static_cast<float*>(dy.data);
    const auto run = [&](bool candidate) {
        if (candidate) {
            gemm.hc_inject(xx, ww, yy, rows, k, true);
        } else {
            gemm.bf16(xx, ww, yy, rows, 4, k, 0, 0, 0, true);
        }
    };
    hipEvent_t start, end;
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
    std::array<std::vector<float>, 2> result;
    std::array<std::array<float, 4>, 2> timings{};
    for (int trial = 0; trial < 4; ++trial) {
        for (int j = 0; j < 2; ++j) {
            const int arm = (j + trial) % 2;
            run(arm);
            check(hipEventRecord(start));
            for (int iteration = 0; iteration < repeats; ++iteration) run(arm);
            check(hipEventRecord(end));
            check(hipEventSynchronize(end));
            float ms = 0;
            check(hipEventElapsedTime(&ms, start, end));
            timings[arm][trial] = ms / repeats;
            if (trial == 0) {
                result[arm].resize(size_t(rows) * 4);
                check(hipMemcpy(result[arm].data(), yy, result[arm].size() * sizeof(float), hipMemcpyDeviceToHost));
            }
        }
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(end));

    // A short chunk must use the same reduction as a full chunk when its
    // BF16 normalization image converts to the same FP16 values.
    constexpr int short_rows = 63;
    std::vector<uint16_t> short_bf16(size_t(short_rows) * k);
    std::transform(x.begin(), x.begin() + short_bf16.size(), short_bf16.begin(), restore_bf16);
    check(hipMemcpy(dx.data, short_bf16.data(), short_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    gemm.hc_inject(xx, ww, yy, short_rows, k, false);
    std::array<float, short_rows * 4> short_result{};
    check(hipMemcpy(short_result.data(), yy, sizeof(short_result), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < short_result.size(); ++i) {
        if (std::bit_cast<uint32_t>(short_result[i]) != std::bit_cast<uint32_t>(result[1][i]))
            throw std::runtime_error("short BF16 inject differs from the full FP16 result");
    }
    std::array<Error, 2> projected{}, consumer{};
    std::vector<double> wf(w.size()), xf(k);
    std::transform(w.begin(), w.end(), wf.begin(), widen);
    for (int row = 0; row < rows; ++row) {
        const auto from = x.begin() + size_t(row) * k;
        std::transform(from, from + k, xf.begin(), widen);
        for (int c = 0; c < 4; ++c) {
            double exact = 0;
            for (int i = 0; i < k; ++i) exact += xf[i] * wf[c * k + i];
            for (int arm = 0; arm < 2; ++arm) {
                const auto got = result[arm][row * 4 + c];
                projected[arm].add(exact, got);
                consumer[arm].add(gain(exact), gain(got));
            }
        }
    }
    std::cout << std::setprecision(9) << "{\"rows\":" << rows << ",\"K\":" << k << ",\"repeats\":" << repeats
              << ",\"short_bf16_rows_checked\":" << short_rows;
    for (int arm = 0; arm < 2; ++arm) {
        std::cout << (arm ? ",\"dot2\":{" : ",\"rocblas\":{") << "\"ms\":[";
        for (int trial = 0; trial < 4; ++trial) std::cout << (trial ? "," : "") << timings[arm][trial];
        std::cout << "],\"inject_vs_fp64\":";
        projected[arm].print();
        std::cout << ",\"gain_vs_fp64\":";
        consumer[arm].print();
        std::cout << '}';
    }
    std::cout << "}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
