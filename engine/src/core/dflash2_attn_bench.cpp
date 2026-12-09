// Synthetic DFlash2 attention A/B, including tail keys, wrapping, stale ring tags and fully masked tiles.
// dflash2_attn_bench [iters=100] [context=2047] [kv_heads=8] [gqa=4]
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* alloc(size_t n) {
    T* d = nullptr;
    ck(cudaMalloc(&d, n * sizeof(T)));
    return d;
}
template <typename T> T* upload(const std::vector<T>& h) {
    T* d = alloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <typename T> std::vector<T> download(T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
}  // namespace

int main(int argc, char** argv) {
    using namespace strata::kernels;
    const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
    const int ctx = argc > 2 ? std::atoi(argv[2]) : 2047;
    constexpr int ring = 2064, window = 2048, hd = kDf2Hd;
    const int nkv = argc > 3 ? std::atoi(argv[3]) : kDf2Kv;
    const int gqa = argc > 4 ? std::atoi(argv[4]) : kDf2Gqa;
    if (iters < 1 || ctx < 0 || ctx >= window || nkv < 1 || gqa < 4 || gqa % 4 != 0) return 2;
    const int groups = nkv * (gqa / 4), kvdim = nkv * hd;
    const int nq = groups * 32, nx = nq * hd, np = kDf2MaxChunks * nq * (hd + 2);
    std::mt19937 rng(29);
    std::normal_distribution<float> normal;
    auto randn = [&](size_t n) {
        std::vector<float> h(n);
        for (float& x : h) x = normal(rng);
        return upload(h);
    };
    const float* q = randn(nx);
    const float *kr = randn(ring * kvdim), *vr = randn(ring * kvdim);
    const float *kb = randn(kDf2Rows * kvdim), *vb = randn(kDf2Rows * kvdim);
    float* part = alloc<float>(np);
    int8_t* xq = alloc<int8_t>(nx);
    float* xd = alloc<float>(nx / 32);
    const int32_t s = ctx < window - 1 ? ctx : ctx + ring - 17;
    const int32_t ep = 2;
    const int32_t* pos = upload(std::vector<int32_t>{s});
    const int32_t* epoch = upload(std::vector<int32_t>{ep});
    std::vector<int64_t> tags(ring, -1);
    for (int k = s - ctx; k < s; ++k) {
        if ((k % 173) >= 40) tags[k % ring] = ((int64_t) ep << 32) | k;
    }
    if (ctx >= 256) for (int k = s - ctx; k < s - ctx + kDf2Chunk; ++k) tags[k % ring] = -1;
    const int64_t* tag = upload(tags);
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    std::vector<int> variants{0, 1, 2, 3};
    bool gfx906 = false;
#if defined(STRATA_HIP_GFX906)
    cudaDeviceProp dev;
    int d = 0;
    ck(cudaGetDevice(&d)); ck(cudaGetDeviceProperties(&dev, d));
    gfx906 = gfx_arch_is_gfx906(dev.gcnArchName);
    if (gfx906) variants.push_back(4);
#endif
    std::vector<float> reference, ref_xd;
    std::vector<int8_t> ref_xq;
    bool ok = true;
    for (int v : variants) {
        df2_attention_variant(v == 0 && gfx906 ? 5 : v);
        const auto run = [&] { df2_attention(q, kr, vr, kb, vb, pos, ring, window, part, xq, xd, nullptr, tag, epoch, nkv, gqa); };
        run(); ck(cudaDeviceSynchronize());
        ck(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) run();
        ck(cudaEventRecord(b)); ck(cudaEventSynchronize(b));
        float ms;
        ck(cudaEventElapsedTime(&ms, a, b));
        const double kv_bytes = 2.0 * (ctx + kDf2Rows) * kvdim * sizeof(float);
        std::printf("ctx %d variant %d: %.2f us, effective K/V %.1f GB/s\n", ctx, v, 1000.0 * ms / iters, kv_bytes * iters / (ms / 1000.0) / 1e9);
        if (v != 0 && v != 4) continue;
        // Merge partials in double before int8 quantization so this measures attention error, not requantization noise.
        const auto hp = download(part, np);
        const auto hq = download(xq, nx);
        const auto hs = download(xd, nx / 32);
        std::vector<float> y(nx);
        for (int qi = 0; qi < nq; ++qi) {
            float mx = -INFINITY;
            for (int c = 0; c < kDf2MaxChunks; ++c) mx = std::max(mx, hp[(c * nq + qi) * (hd + 2)]);
            double den = 0.0, acc[hd] = {};
            for (int c = 0; c < kDf2MaxChunks; ++c) {
                const float* p = hp.data() + (c * nq + qi) * (hd + 2);
                if (p[0] == -INFINITY) continue;
                const double w = std::exp((double) p[0] - mx);
                den += w * p[1];
                for (int j = 0; j < hd; ++j) acc[j] += w * p[j + 2];
            }
            for (int j = 0; j < hd; ++j) y[qi * hd + j] = (float) (acc[j] / den);
        }
        if (v == 0) { reference = y; ref_xq = hq; ref_xd = hs; }
        else {
            double err = 0.0, norm = 0.0, qerr = 0.0, qnorm = 0.0;
            for (int i = 0; i < nx; ++i) {
                const double a = reference[i], e = y[i] - a;
                err += e * e; norm += a * a;
                const double q = ref_xq[i] * ref_xd[i / 32], qe = hq[i] * hs[i / 32] - q;
                qerr += qe * qe; qnorm += q * q;
            }
            const double rel = std::sqrt(err / norm), qrel = std::sqrt(qerr / qnorm);
            std::printf("FP16 vs FP32 relative RMS %.6g before quantizing, %.6g after dequantizing\n", rel, qrel);
            ok &= rel < 1e-3 && qrel < 5e-3;
        }
    }
    return ok ? 0 : 1;
}
