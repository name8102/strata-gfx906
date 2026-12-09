// MI50 prompt recurrence: raw FP32 output and continuation state, from nonzero state.
#include "strata/core/geometry.hpp"
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/prefill/kernels.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace P = strata::prefill;
namespace {
constexpr auto G = strata::core::kCompiledGeometry;
constexpr int S = G.ssm_state_size, HK = G.ssm_k_heads, HV = G.ssm_v_heads, C = G.ssm_conv_channels;
void check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); }
}
template <class X = float> struct Buffer {
    size_t n;
    X* data;
    explicit Buffer(size_t size) : n(size) { check(cudaMalloc(&data, n * sizeof(X))); }
    ~Buffer() { (void) cudaFree(data); }
    void upload(const std::vector<X>& v) { check(cudaMemcpy(data, v.data(), n * sizeof(X), cudaMemcpyHostToDevice)); }
    std::vector<X> download() const {
        std::vector<X> v(n);
        check(cudaMemcpy(v.data(), data, n * sizeof(X), cudaMemcpyDeviceToHost));
        return v;
    }
};
double relative(const std::vector<float>& ref, const std::vector<float>& got) {
    double e = 0, r = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double x = ref[i], d = double(got[i]) - x;
        e += d * d; r += x * x;
    }
    return std::sqrt(e / r);
}

std::vector<float> read_f32(const std::filesystem::path& path, size_t n) {
    std::vector<float> x(n);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(x.data()), n * sizeof(float)) || file.peek() != EOF)
        throw std::runtime_error("wrong replay input size: " + path.string());
    return x;
}

void write_f32(const std::filesystem::path& path, const std::vector<float>& x) {
    std::ofstream file(path, std::ios::binary);
    if (!file.write(reinterpret_cast<const char*>(x.data()), x.size() * sizeof(float)))
        throw std::runtime_error("cannot write replay output: " + path.string());
}

// Reuse the actual WY kernel, with the same state layout as Prefill.
// Separate prefix replay exposes block-end states without changing wy_scan.
int replay(int tokens, const std::filesystem::path& input, const std::filesystem::path& output) {
    if (tokens <= 0 || !std::filesystem::create_directory(output))
        throw std::runtime_error("replay needs a positive token count and a new output directory");
    Buffer h(size_t(tokens) * C), gate(size_t(tokens) * HV), beta(size_t(tokens) * HV);
    Buffer y(size_t(tokens) * HV * S), state(S * HV * S);
    h.upload(read_f32(input / "qkv.f32", h.n));
    gate.upload(read_f32(input / "gate.f32", gate.n));
    beta.upload(read_f32(input / "beta.f32", beta.n));
    const auto initial = read_f32(input / "state.f32", state.n);
    // Compare a few block boundaries, not a quadratic replay of a long prefix.
    std::vector<int> prefixes;
    for (auto t : {16, 32, tokens}) if (t <= tokens && (prefixes.empty() || t != prefixes.back())) prefixes.push_back(t);
    for (int t : prefixes) {
        state.upload(initial);
        if (!P::gdn_wy_gfx906(state.data, h.data, gate.data, beta.data, y.data, t, nullptr))
            throw std::runtime_error("WY replay dispatch unavailable");
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        write_f32(output / ("state-" + std::to_string(t) + ".f32"), state.download());
    }
    write_f32(output / "output.f32", y.download());
    return 0;
}
}

int main(int argc, char** argv) try {
    if (argc == 5 && std::string_view(argv[1]) == "--replay") return replay(std::stoi(argv[2]), argv[3], argv[4]);
    bool dispatch_norm = false;
    std::vector<int> lens;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--dispatch-norm") dispatch_norm = true;
        else lens.push_back(std::atoi(argv[i]));
    }
    if (lens.empty()) lens = dispatch_norm ? std::vector<int>{257, 8192} : std::vector<int>{256, 257, 2048, 8192};
    int device = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess ||
        std::string_view(p.gcnArchName).substr(0, 6) != "gfx906") return 77;
    int fails = 0;
    for (int T : lens) {
        if (T <= 0) return 2;
        std::mt19937 gen(11);
        std::normal_distribution<float> normal(0, 1);
        std::uniform_real_distribution<float> uniform(0, 1);
        Buffer h(size_t(T) * C), gate(size_t(T) * HV), beta(size_t(T) * HV), y(size_t(T) * HV * S), state(S * HV * S);
        std::vector<float> st(state.n), v(h.n), g(gate.n), b(beta.n);
        for (auto& x : st) x = 0.1f * normal(gen);
        for (auto& x : v) x = normal(gen);
        for (int t = 0; t < T; ++t) {
            for (int hh = 0; hh < 2 * HK; ++hh) {
                float* row = &v[size_t(t) * C + hh * S];
                float norm = 0;
                for (int r = 0; r < S; ++r) norm += row[r] * row[r];
                for (int r = 0; r < S; ++r) row[r] /= std::sqrt(norm + 1e-6f);
            }
            for (int hh = 0; hh < HV; ++hh) {
                // Mix rapidly forgetting, long-memory and non-decaying heads in each launch.
                g[size_t(t) * HV + hh] = -uniform(gen) * (hh % 3 == 0 ? 2.0f : hh % 3 == 1 ? 0.02f : 0.0f);
                b[size_t(t) * HV + hh] = uniform(gen);
            }
        }
        h.upload(v); gate.upload(g); beta.upload(b);
        std::vector<float>().swap(v);
        cudaEvent_t a, z; check(cudaEventCreate(&a)); check(cudaEventCreate(&z));
        std::vector<float> yr, sr;
        for (int mode : {0, 2}) {
            if (dispatch_norm) break;
            auto run = [&] {
                if (mode == 0) P::gdn_recurrence_state_only(state.data, h.data, gate.data, beta.data, y.data, T, nullptr);
                else if (!P::gdn_wy_gfx906(state.data, h.data, gate.data, beta.data, y.data, T, nullptr)) std::exit(2);
            };
            state.upload(st); run(); check(cudaGetLastError()); check(cudaDeviceSynchronize());
            auto yh = y.download(), sh = state.download();
            double ey = 0, es = 0;
            if (mode == 0) { yr = std::move(yh); sr = std::move(sh); }
            else { ey = relative(yr, yh); es = relative(sr, sh); fails += !(ey < 1e-3 && es < 1e-3); }
            float times[5];
            for (float& ms : times) {
                state.upload(st);
                check(cudaEventRecord(a)); run(); check(cudaGetLastError()); check(cudaEventRecord(z)); check(cudaEventSynchronize(z));
                check(cudaEventElapsedTime(&ms, a, z));
            }
            std::sort(times, times + 5);
            std::printf("T=%d %-11s %8.3f ms, rel RMS output %.4g state %.4g\n", T,
                        mode == 0 ? "quad2c" : "WY", times[2], ey, es);
        }
        if (dispatch_norm) {
            if (T < 256) return 2;
            const int ld = HV * S + 16;
            Buffer zg(y.n), gamma(S);
            Buffer<uint16_t> y16(size_t(T) * ld);
            std::vector<float> zh(zg.n), gh(gamma.n);
            for (auto& x : zh) x = normal(gen);
            for (auto& x : gh) x = 0.5f + uniform(gen);
            zg.upload(zh); gamma.upload(gh);
            std::vector<float>().swap(zh);
            std::vector<uint16_t> ref;
            for (bool wy : {false, true}) {
                auto run = [&] {
                    if (wy) {
                        P::gdn_recurrence(state.data, h.data, gate.data, beta.data, zg.data, gamma.data,
                                          1e-6f, y.data, y16.data, T, nullptr, ld);
                    } else {
                        P::gdn_recurrence_variant(5, state.data, h.data, gate.data, beta.data, zg.data, gamma.data,
                                                  1e-6f, y.data, y16.data, T, nullptr, ld);
                    }
                    check(cudaGetLastError());
                };
                check(cudaMemset(y16.data, 0xa5, y16.n * sizeof(uint16_t)));
                state.upload(st); run(); check(cudaDeviceSynchronize());
                auto got = y16.download();
                size_t padding_writes = 0;
                double e2 = 0, ref2 = 0;
                if (!wy) ref = std::move(got);
                else {
                    for (int t = 0; t < T; ++t) {
                        const size_t row = size_t(t) * ld;
                        for (int c = 0; c < HV * S; ++c) {
                            const double a = __half2float(__builtin_bit_cast(__half, ref[row + c]));
                            const double b = __half2float(__builtin_bit_cast(__half, got[row + c]));
                            ref2 += a * a;
                            e2 += (a - b) * (a - b);
                        }
                        for (int c = HV * S; c < ld; ++c) padding_writes += got[row + c] != 0xa5a5;
                    }
                }
                const double err = wy ? std::sqrt(e2 / ref2) : 0;
                fails += (wy && !(err > 0 && err < 1e-3)) || padding_writes != 0;
                float times[5];
                for (float& ms : times) {
                    state.upload(st);
                    check(cudaEventRecord(a)); run(); check(cudaEventRecord(z)); check(cudaEventSynchronize(z));
                    check(cudaEventElapsedTime(&ms, a, z));
                }
                std::sort(times, times + 5);
                std::printf("T=%d %-11s %8.3f ms, rel RMS y16 %.4g, padding writes %zu\n", T,
                            wy ? "WY+norm" : "quad2c+norm", times[2], err, padding_writes);
            }
        }
        check(cudaEventDestroy(a)); check(cudaEventDestroy(z));
    }
    return fails ? 1 : 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
}
