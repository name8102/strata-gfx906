// Compare prompt attention or Window attention with the split/merge INT8 reference.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_pattn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_pattn_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
    return p;
}
template <typename T> T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
// positive fp16 scale in [1/64, 1/32): codes up to 127 give |x| < 4
uint16_t f16_scale_q8(uint32_t r) { return (uint16_t) ((9u << 10) | (r & 0x3FFu)); }

struct Error {
    double delta2 = 0.0, ref2 = 0.0, max_abs = 0.0, max_ref = 0.0;
    bool finite = true;
    bool equal(const std::vector<float>& a, const std::vector<float>& b) {
        double peak = 0.0, ref = 0.0, d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            finite &= std::isfinite(b[i]);
            const double d = (double) b[i] - a[i];
            d2 += d * d;
            r2 += (double) a[i] * a[i];
            peak = std::max(peak, std::fabs(d));
            ref = std::max(ref, std::fabs((double) a[i]));
        }
        delta2 += d2; ref2 += r2;
        max_abs = std::max(max_abs, peak); max_ref = std::max(max_ref, ref);
        constexpr double rms_limit = 0.0025;
        return finite && d2 <= rms_limit * rms_limit * r2 && peak <= 4 * rms_limit * ref;
    }
    void print() const {
        std::printf("QSA error: normalized RMS %.6g, peak abs %.6g (reference peak %.6g)\n",
                    ref2 > 0.0 ? std::sqrt(delta2 / ref2) : 0.0, max_abs, max_ref);
    }
};

constexpr int64_t kCells = 40960;   // the cells this harness can address
constexpr int64_t kHole = 8192;     // 64 unresident pages in a row: cells [kHole, kHole + 256)

void selection(int32_t* ids, int64_t cap, int width, int shape, std::mt19937& rng) {
    const int64_t w = std::max<int64_t>(0, std::min<int64_t>(width, cap));
    if (shape == 0) {   // the drafter's window: consecutive cells, often across the unresident run
        int64_t start;
        if (rng() % 2 == 0) start = std::max<int64_t>(0, kHole - 64 * (int64_t) (rng() % 8));
        else start = (int64_t) (rng() % (uint32_t) (kCells - std::max<int64_t>(w, 1)));
        if (start + w > kCells) start = kCells - w;
        for (int64_t j = 0; j < cap; ++j) ids[j] = (int32_t) ((start + j) % kCells);
    } else if (shape == 1) {   // the indexer's: ascending with gaps
        std::vector<int32_t> v((size_t) cap);
        for (auto& x : v) x = (int32_t) (rng() % (uint32_t) kCells);
        std::sort(v.begin(), v.begin() + w);
        std::copy(v.begin(), v.end(), ids);
    } else {   // unordered, with repeats
        for (int64_t j = 0; j < cap; ++j) ids[j] = (int32_t) (rng() % (uint32_t) kCells);
    }
}

struct Harness {
    k::QsaShapes s = k::qsa_real_shapes();
    k::QsaAttnPools pools;
    float *q = nullptr, *scratch_ref = nullptr, *scratch_new = nullptr, *attn_ref = nullptr, *attn_new = nullptr;
    int32_t *ids = nullptr, *steps = nullptr;
    std::vector<void*> to_free;
    Error error;

    template <typename T> T* keep(T* p) { to_free.push_back(p); return p; }

    void init(std::mt19937& rng, int64_t max_q, int64_t max_cap, bool decode) {
        const int64_t PS = s.page_size, pages = kCells / PS, H = s.n_head_kv, D = s.head_dim;
        std::vector<int32_t> tab((size_t) pages);   // logical page -> physical page: a permutation, with holes
        for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) i;
        std::shuffle(tab.begin(), tab.end(), rng);
        for (int64_t i = 0; i < pages; ++i)
            if (rng() % 32u == 0) tab[(size_t) i] = -1;
        for (int64_t i = kHole / PS; i < (kHole + 256) / PS; ++i) tab[(size_t) i] = -1;
        const int64_t rows = pages * H * PS;
        pools.page_table = keep(upload(tab));
        std::vector<int8_t> c((size_t) (rows * D));
        for (auto& x : c) x = (int8_t) ((int) (rng() % 255u) - 127);
        pools.k_q = keep(upload(c));
        for (auto& x : c) x = (int8_t) ((int) (rng() % 255u) - 127);
        pools.v_q = keep(upload(c));
        std::vector<uint16_t> sc((size_t) (rows * (D / 64)));
        for (auto& x : sc) x = f16_scale_q8(rng());
        pools.k_scale = keep(upload(sc));
        for (auto& x : sc) x = f16_scale_q8(rng());
        pools.v_scale = keep(upload(sc));
        q = keep(dalloc<float>((size_t) (max_q * s.n_head * D)));
        ids = keep(dalloc<int32_t>((size_t) (max_q * max_cap)));
        steps = keep(dalloc<int32_t>((size_t) (max_q * k::kStepCount)));
        const size_t sf = (size_t) (k::qsa_decode_attn_scratch_floats(max_cap, s) * (uint64_t) max_q);
        scratch_ref = keep(dalloc<float>(sf));
        if (decode) scratch_new = keep(dalloc<float>(sf));
        attn_ref = keep(dalloc<float>((size_t) (max_q * s.n_head * D)));
        attn_new = keep(dalloc<float>((size_t) (max_q * s.n_head * D)));
    }
    ~Harness() {
        for (void* p : to_free) (void) cudaFree(p);
    }

    bool run(int64_t cap, int n_q, const std::vector<int32_t>& widths, std::mt19937& rng, bool decode,
             long long& nonzero) {
        const int64_t D = s.head_dim, NH = s.n_head;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hq((size_t) (n_q * NH * D));
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        std::vector<int32_t> hid((size_t) (n_q * cap));
        std::vector<int32_t> hst((size_t) (n_q * k::kStepCount), 0);
        for (int i = 0; i < n_q; ++i) {
            auto* row = hid.data() + (size_t) i * cap;
            const int width = widths[(size_t) i];
            selection(row, cap, width, (int) (rng() % 3u), rng);
            if (!decode) {
                if (i == 0 && width <= 256) std::fill_n(row, width, (int32_t) kHole);
                std::fill(row + width, row + cap, INT32_MAX);
            }
            hst[(size_t) i * k::kStepCount + k::kStepWidth] = width;
        }
        ck(cudaMemcpy(ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        const size_t n = (size_t) (n_q * NH * D);
        const size_t sbytes = (size_t) k::qsa_decode_attn_scratch_floats(cap, s) * (size_t) n_q * 4;

        // The reference uses FP32 operands with the split/merge path.
        ck(cudaMemset(scratch_ref, 0xFF, sbytes), "scratch_ref fill");
        ck(cudaMemset(attn_ref, 0xFF, n * 4), "attn_ref fill");
        k::qsa_decode_attn_chunks_only(q, pools, ids, steps, cap, s, scratch_ref, n_q, 1, nullptr);
        k::qsa_decode_attn_merge_only(steps, cap, s, scratch_ref, attn_ref, n_q, 0, nullptr);
        ck(cudaDeviceSynchronize(), "reference");
        std::vector<float> a(n), b(n);
        ck(cudaMemcpy(a.data(), attn_ref, n * 4, cudaMemcpyDeviceToHost), "read reference");
        nonzero = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i])) { std::puts("FAIL: the reference has a non-finite value"); return false; }
            if (a[i] != 0.0f) ++nonzero;
        }

        ck(cudaMemset(attn_new, 0x7F, n * 4), "candidate output fill");
        if (decode) {
            ck(cudaMemset(scratch_new, 0xFF, sbytes), "decode scratch fill");
            k::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch_new, attn_new, n_q, nullptr);
        } else {
            k::qsa_pattn_batch(q, pools, ids, steps, cap, s, attn_new, n_q, nullptr);
        }
        ck(cudaDeviceSynchronize(), "candidate");
        ck(cudaMemcpy(b.data(), attn_new, n * 4, cudaMemcpyDeviceToHost), "read candidate");
        const bool zero = decode || widths.front() > 256 ||
                          std::all_of(b.begin(), b.begin() + NH * D, [](float x) { return x == 0.0f; });
        const bool accurate = error.equal(a, b);
        if (!zero || !accurate) {
            std::printf("FAIL: cap %lld, %d queries, widths", (long long) cap, n_q);
            for (int32_t w : widths) std::printf(" %d", w);
            std::puts(zero ? "" : ": nonzero output for an entirely masked selection");
        }
        return zero && accurate;
    }
};
}  // namespace

int main(int argc, char** argv) {
    int device = 0;
    bool decode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--decode") == 0) decode = true;
        else {
            std::fprintf(stderr, "usage: qsa_pattn_parity [--device N] [--decode]\n");
            return 2;
        }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    ck(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    if (prop.warpSize != 64 || !k::gfx_arch_is_gfx906(prop.gcnArchName)) {
        std::puts("SKIP: expected gfx906 with wave64");
        return 77;
    }
    std::printf("QSA %s attention on device %d (%s)\n", decode ? "Window" : "Prefill", device, prop.name);

    std::mt19937 rng(20261026u);
    Harness hx;
    hx.init(rng, 40, 2112, decode);
    constexpr int32_t base_widths[] = {0, 1, 63, 64, 65, 1023, 1024, 1025, 2051, 2112, 15, 16, 17, 31, 32, 33};
    constexpr int n_base = sizeof(base_widths) / sizeof(base_widths[0]);
    long long cases = 0, failed = 0, nonzero_total = 0;
    for (int64_t cap : {64, 130, 2051, 2112}) {
        for (int n_q : {1, 2, 3, 7, 40}) {
            for (int wc = 0; wc < n_base + 3; ++wc) {
                std::vector<int32_t> widths;
                for (int i = 0; i < n_q; ++i)
                    widths.push_back(std::min<int32_t>(cap, base_widths[wc < n_base ? wc : rng() % n_base]));
                long long nz = 0;
                if (!hx.run(cap, n_q, widths, rng, decode, nz)) ++failed;
                nonzero_total += nz;
                ++cases;
            }
        }
    }
    const bool pass = failed == 0 && nonzero_total > 0;
    std::printf("qsa_pattn_parity: %lld cases, %lld differ, %lld nonzero reference values -> %s\n",
                cases, failed, nonzero_total, pass ? "PASS" : "FAIL");
    hx.error.print();
    return pass ? 0 : 1;
}
