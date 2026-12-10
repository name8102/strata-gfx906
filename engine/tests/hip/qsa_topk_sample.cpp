// Workstation Prefill selector: compare complete ID buffers to the counted
// selector and an independent cell-budget oracle, including packed scorer input.
#include "strata/kernels/qsa_select.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace k = strata::kernels;
namespace {
void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(e));
        std::exit(2);
    }
}

template <class T> struct Device {
    T* p = nullptr;
    size_t bytes;
    explicit Device(size_t n) : bytes(n * sizeof(T)) { check(hipMalloc(&p, bytes)); }
    ~Device() { check(hipFree(p)); }
    void upload(const T* src) { check(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice)); }
    void download(T* dst) const { check(hipMemcpy(dst, p, bytes, hipMemcpyDeviceToHost)); }
};

std::vector<int32_t> oracle(const float* row, int n, int width, int cap) {
    const int nb = (n + 3) / 4;
    std::vector<int> order(nb);
    std::iota(order.begin(), order.end(), 0);
    const auto before = [&](int a, int b) {
        if (std::isnan(row[a])) return std::isnan(row[b]) && a < b;
        if (std::isnan(row[b])) return true;
        return row[a] == row[b] ? a < b : row[a] > row[b];
    };
    const int top = std::min(nb, (width + 3) / 4 + 1);
    std::partial_sort(order.begin(), order.begin() + top, order.end(), before);
    std::vector<int32_t> out;
    for (int j = 0; j < top && (int) out.size() < width; ++j)
        for (int c = order[j] * 4; c < n && c < order[j] * 4 + 4 && (int) out.size() < width; ++c)
            out.push_back(c);
    std::sort(out.begin(), out.end());
    out.resize(cap, -99);
    return out;
}

// At the 16K gate, fewer than 384 high-score blocks cannot cover 2,051
// cells. Conversely, keeping the unprobed blocks overflows the cache.
void poison(float* row, int full, bool overflow) {
    constexpr int probes = 1024;
    std::fill_n(row, full, overflow ? 10.f : 0.f);
    for (int i = 0; i < (overflow ? probes : 384); ++i) {
        uint32_t h = (uint32_t) (i + 1) * 0x9e3779b9u;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        const int lo = i * full / probes, hi = (i + 1) * full / probes;
        row[lo + (h ^ (h >> 13)) % (hi - lo)] = overflow ? 0.f : 10.f;
    }
}

bool run_case(int ctx, int nq, bool packed) {
    const auto s = k::qsa_real_shapes();
    const int stride = std::max(ctx, 262144) / 4 + 2, active = ctx / 4 + 1;
    const int cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    constexpr float inf = std::numeric_limits<float>::infinity();
    std::vector<float> scores((size_t) nq * stride, inf);
    std::vector<int32_t> steps(nq * k::kStepCount);
    std::mt19937 rng(31723);
    for (int q = 0; q < nq; ++q) {
        const int variant = (q + q / 8) % 8;
        const int n = !packed && variant == 0 ? 2051 : !packed && variant == 1 ? 2052 : ctx - nq + q + 1;
        const int full = n / 4, tail = n % 4;
        k::qsa_step_fill(steps.data() + q * k::kStepCount, n - 1, s);
        if (packed) continue;
        auto* row = scores.data() + (size_t) q * stride;
        for (int j = 0; j < full; ++j) {
            const uint32_t x = rng();
            const float nan = std::bit_cast<float>(0x7fc00000u | (x & 0x3ffu) | (x << 31));
            row[j] = (x >> 8) * 0x1p-24f;
            if (variant == 4) row[j] = nan;
            if (variant == 5) row[j] = (x & 1u) ? -0.f : 0.f;
            if (variant == 6) row[j] = j < 32 ? inf : (j < 256 ? -inf : nan);
            if (variant == 7) row[j] = (x >> 28) * 0.125f;
        }
        if (ctx == 16384 && (variant == 2 || variant == 3)) poison(row, full, variant == 3);
        if (tail) row[full] = variant & 1 ? -inf : 1e9f;
        if (n == 262144) row[full - 1] = inf;
    }
    Device<int32_t> st(steps.size());
    Device<float> sc(scores.size());
    st.upload(steps.data());
    sc.upload(scores.data());
    if (packed) {
        std::vector<float> keys((size_t) active * s.idx_dim), queries((size_t) nq * s.idx_n_head * s.idx_dim);
        auto value = [&] { return ((int) (rng() & 4095u) - 2048) * 0x1p-11f; };
        std::generate(keys.begin(), keys.end(), value);
        std::generate(queries.begin(), queries.end(), value);
        Device<float> dk(keys.size()), dq(queries.size()), ordinary(scores.size());
        Device<uint32_t> pk(keys.size() / 2), pq(queries.size() / 2);
        dk.upload(keys.data());
        dq.upload(queries.data());
        ordinary.upload(scores.data());
        const auto* dead = dk.p + (active - 1) * s.idx_dim;
        k::qsa_pack_score_operands(dk.p, dq.p, active - 1, nq, pk.p, pq.p, nullptr);
        k::qsa_block_scores_packed(dead, dq.p, pk.p, pq.p, st.p, nq, stride, active, sc.p, nullptr);
        if (!k::qsa_block_scores_tc(dk.p, dead, dq.p, st.p, nq, stride, s, ordinary.p, nullptr, active)) return false;
        std::vector<float> unpacked(scores.size());
        ordinary.download(unpacked.data());
        sc.download(scores.data());
        for (int q = 0; q < nq; ++q) {
            const size_t off = (size_t) q * stride;
            const int live = (steps[q * k::kStepCount + k::kStepNKv] + 3) / 4;
            for (int b = 0; b < live; ++b) {
                if (std::bit_cast<uint32_t>(scores[off + b]) != std::bit_cast<uint32_t>(unpacked[off + b])) {
                    std::fprintf(stderr, "packed scorer differs at row %d, block %d\n", q, b);
                    return false;
                }
            }
        }
    }
    std::vector<int32_t> a((size_t) nq * cap, -99), b(a);
    Device<int32_t> legacy(a.size()), selected(b.size());
    legacy.upload(a.data());
    selected.upload(b.data());
    k::qsa_block_topk(sc.p, st.p, nq, stride, cap, s, legacy.p, nullptr, active);
    k::qsa_block_topk_prefill(sc.p, st.p, nq, stride, cap, s, selected.p, nullptr, active);
    legacy.download(a.data());
    selected.download(b.data());
    for (int q = 0; q < nq; ++q) {
        const int32_t* step = steps.data() + q * k::kStepCount;
        const auto gold = oracle(scores.data() + (size_t) q * stride, step[k::kStepNKv], step[k::kStepWidth], cap);
        if (!std::equal(gold.begin(), gold.end(), a.begin() + (size_t) q * cap) ||
            !std::equal(gold.begin(), gold.end(), b.begin() + (size_t) q * cap)) {
            std::fprintf(stderr, "QSA Prefill TopK differs at context %d, row %d, batch %d, packed=%d\n", ctx, q, nq, packed);
            return false;
        }
    }
    std::printf("QSA Prefill TopK: context %d, batch %d, packed=%d: PASS\n", ctx, nq, packed);
    return true;
}
}  // namespace

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (prop.warpSize != 64 || !std::string_view(prop.gcnArchName).starts_with("gfx906")) return 77;
    bool ok = true;
    for (const int ctx : {16383, 16384, 262144, 262147, 524288}) ok = run_case(ctx, 256, false) && ok;
    ok = run_case(16387, 255, false) && ok;
    ok = run_case(16387, 256, true) && ok;
    return ok ? 0 : 1;
}
