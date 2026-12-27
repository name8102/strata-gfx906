// Check both logical warps of a wave, including odd window widths. A tie
// inside one lane must select its first ID, even when that ID is zero.
#include "strata/kernels/verify_kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>

namespace {
void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(2);
    }
}

struct Window {
    float scores[8][256], weights[8][8];
    int32_t slots[256], ids[8][8], plan[512];
};
}  // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count) return 77;
    Window host{}, *gpu;
    check(hipMalloc(&gpu, sizeof(Window)));
    std::iota(host.slots, host.slots + 256, 0);
    std::mt19937 rng(906);
    for (int width = 1; width <= 8; ++width) {
        for (int trial = 0; trial < 32; ++trial) {
            for (auto& row : host.scores) {
                for (float& v : row) v = trial == 0 ? 0.0f : float(rng() % 31) * 0.25f;
                if (trial > 1) row[rng() % 256] = NAN;
            }
            check(hipMemcpy(gpu, &host, sizeof(Window), hipMemcpyHostToDevice));
            strata::kernels::route_and_plan_256x8(
                gpu->scores[0], gpu->ids[0], gpu->weights[0], width, gpu->slots,
                reinterpret_cast<const uint8_t*>(gpu->slots), nullptr, 4, gpu->plan, width * 8, nullptr);
            check(hipMemcpy(&host, gpu, sizeof(Window), hipMemcpyDeviceToHost));
            for (int t = 0; t < width; ++t) {
                const float* row = host.scores[t];
                int order[256];
                std::iota(order, order + 256, 0);
                std::stable_sort(order, order + 256, [&](int a, int b) {
                    return !std::isnan(row[a]) && (std::isnan(row[b]) || row[a] > row[b]);
                });
                double sum = 0;
                for (int r = 0; r < 8; ++r) sum += std::exp(double(row[order[r]]));
                for (int r = 0; r < 8; ++r) {
                    const double ref = std::exp(double(row[order[r]])) / sum;
                    if (host.ids[t][r] == order[r] && std::abs(host.weights[t][r] - ref) < 1e-6) continue;
                    std::fprintf(stderr, "width=%d trial=%d row=%d rank=%d expected=%d got=%d weight=%g ref=%g\n",
                                 width, trial, t, r, order[r], host.ids[t][r], host.weights[t][r], ref);
                    return 1;
                }
            }
        }
    }
    check(hipFree(gpu));
}
