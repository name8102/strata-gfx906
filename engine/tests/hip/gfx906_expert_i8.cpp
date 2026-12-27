// Exercise the automatic gfx906 expert dispatch. The Q8 and INT8 paths
// use different rounded inputs; their outputs need only agree within tolerance.
// H15 is checked against a double-accumulation reference on the actual INT8 X.
#include "strata/ops/moe.hpp"
#include "strata/ops/projection.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace ops = strata::ops;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    ck(cudaDeviceSynchronize(), "memset sync");   // (a legacy-stream memset may still be queued when the first kernel of the non-blocking stream runs: it zeroed the activations)
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 42: return "Q2_0";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 6: return "Q5_0";
        case 8: return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 7: return "Q5_1";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 6 || t == 8 || t == 7 ? 32 : t == 42 ? 64 : 256; }

// `rows` rows of `n` values of format t: random bytes (every code is valid for these formats), then a finite fp16 scale in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {   // the fp16 scale starts the block: 2^-13 .. 2^-6
        const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
        if (t == 29) {   // IQ1_M: the fp16 scale is spread over the top nibbles of the block's four 16-bit scale words (bytes 48..55)
            for (int i = 0; i < 4; ++i) w[o + 48 + 2 * i + 1] = (uint8_t) ((w[o + 48 + 2 * i + 1] & 0x0F) | (((h >> (4 * i)) & 15) << 4));
            continue;
        }
        if (t == 14) {   // Q6_K: d is the block's last two bytes (offset 208); the ql / qh / int8 scale bytes stay random
            std::memcpy(&w[o + 208], &h, 2);
            continue;
        }
        std::memcpy(&w[o], &h, 2);
        if (t == 12 || t == 13 || t == 7) {   // Q4_K / Q5_K: dmin, Q5_1: m, the second fp16 of the block, either sign
            const uint16_t h2 = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&w[o + 2], &h2, 2);
        }
    }
    return w;
}

struct Setup {
    ops::ExpertWeights L;
    int T, cap, n_blobs;
    size_t slot;
    uint8_t *blobs, *xq, *xq8, *scr;   // xq: the q8_1 image of native_expert_grouped; xq8: native_expert_i8's own image (FP32 scales)
    size_t scr_bytes, out_floats;
    float* out;
    unsigned long long* ptr;
    int32_t *start, *n, *dst, *tok;
    int active_lo = 0, active_hi = 0;
    std::vector<int32_t> dst_h;

    Setup(int gu, int dt, int64_t H, int64_t FF, int tokens, int k_per_token, int blobs_n, std::mt19937& rng, cudaStream_t s) {
        L = k::native_expert_layout(gu, dt, H, FF);
        T = tokens;
        cap = T * k_per_token;
        n_blobs = blobs_n;
        slot = (L.bytes + 255) & ~(size_t) 255;
        blobs = dalloc<uint8_t>(slot * (size_t) n_blobs);
        for (int b = 0; b < n_blobs; ++b) {
            auto blob = random_rows(gu, 2 * FF, H, rng);
            const auto down = random_rows(dt, H, FF, rng);
            blob.insert(blob.end(), down.begin(), down.end());
            if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
            ck(cudaMemcpy(blobs + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        ops::quantize_expert_input({dx, T, H, H}, ops::Q8Output::compact(xq, T, H), s);
        xq8 = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        ops::quantize_expert_input({dx, T, H, H}, ops::QuantizedRows<ops::ActivationFormat::i8, true>::compact(xq8, T, H), s);
        ck(cudaStreamSynchronize(s), "quantize");
        cudaFree(dx);
        scr_bytes = k::native_expert_scratch_bytes(cap, FF);
        scr = dalloc<uint8_t>(scr_bytes);
        out_floats = (size_t) cap * H;
        out = dalloc<float>(out_floats);
        ptr = dalloc<unsigned long long>(cap);
        start = dalloc<int32_t>(cap + 1);
        n = dalloc<int32_t>(1);
        dst = dalloc<int32_t>(cap);
        tok = dalloc<int32_t>(cap);
    }
    ~Setup() {
        cudaFree(blobs); cudaFree(xq); cudaFree(xq8); cudaFree(scr); cudaFree(out);
        cudaFree(ptr); cudaFree(start); cudaFree(n); cudaFree(dst); cudaFree(tok);
    }
    // groups of these sizes from entry `base` on, each its own blob; every other entry row of `out` is a destination nobody uses
    int plan_sizes(const std::vector<int>& sizes, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> tk(0, T - 1);
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, base), tk_v, ds(cap);
        for (const int m : sizes) {
            p.push_back((unsigned long long) (blobs + slot * (size_t) (p.size() % (size_t) n_blobs)));
            st.push_back(st.back() + m);
        }
        if (st.back() > cap) { std::fprintf(stderr, "plan: %d entries > cap %d\n", st.back(), cap); std::exit(2); }
        const int ng = (int) p.size();
        active_lo = base;
        active_hi = st.back();
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), rng);   // scattered rows of `out`
        dst_h = ds;
        for (int e = 0; e < cap; ++e) tk_v.push_back(tk(rng));
        if (ng) ck(cudaMemcpy(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(n, &ng, 4, cudaMemcpyHostToDevice), "n");
        ck(cudaMemcpy(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(tok, tk_v.data(), tk_v.size() * 4, cudaMemcpyHostToDevice), "tok");
        return ng;
    }
    std::vector<float> result(bool i8, int groups, int junk, cudaStream_t s) {
        ck(cudaMemsetAsync(out, 0xFF, out_floats * 4, s), "memset");   // (on the same stream: a legacy-stream cudaMemset is not ordered against a non-blocking stream)
        ck(cudaMemsetAsync(scr, junk, scr_bytes, s), "memset");
        const ops::ExpertBatch batch{ptr, start, n, dst, tok, groups, cap};
        const ops::F32Output output{out, cap, L.n_embd, L.n_embd};
        if (i8) ops::routed_experts(L, batch, ops::I8Rows::compact(xq8, T, L.n_embd), {scr, scr_bytes}, output, s);
        else ops::routed_experts(L, batch, ops::Q8Rows::compact(xq, T, L.n_embd), {scr, scr_bytes}, output, s);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> o(out_floats);
        ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        return o;
    }
};

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Only routed destinations may change. Do not let a NaN in either
// active image pass a tolerance check or count inactive rows in the RMS.
double scatter_error(const Setup& S, const std::vector<float>& ref, const std::vector<float>& got) {
    std::vector<bool> active(S.cap);
    for (int e = S.active_lo; e < S.active_hi; ++e) active[S.dst_h[e]] = true;
    constexpr double bad = std::numeric_limits<double>::infinity();
    double e2 = 0, r2 = 0;
    for (int r = 0; r < S.cap; ++r) {
        for (int64_t col = 0; col < S.L.n_embd; ++col) {
            const auto i = r * S.L.n_embd + col;
            if (!active[r]) {
                uint32_t bits;
                std::memcpy(&bits, &got[i], sizeof(bits));
                if (bits != 0xffffffffu) return bad;
                continue;
            }
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return bad;
            const double delta = double(got[i]) - ref[i];
            e2 += delta * delta;
            r2 += double(ref[i]) * ref[i];
        }
    }
    if (S.active_hi == S.active_lo) return 0;
    return r2 > 0 ? std::sqrt(e2 / r2) : bad;
}

// The input and INT8 codes stay fixed. The Window hidden scale no longer
// rounds to FP16. Exercise mixed formats and groups crossing the LDS tile.
void check_window_expert(int gu, int down, cudaStream_t stream, std::mt19937& rng) {
    Setup S(gu, down, 2048, 512, 8, 8, 3, rng, stream);
    const int groups = S.plan_sizes({1, 0, 2, 3, 4, 5, 8}, 3, rng);
    const auto ref = S.result(false, groups, 0, stream);
    S.L.decode_window = true;
    const auto got = S.result(false, groups, 0, stream);
    const double rel = scatter_error(S, ref, got);
    if (!same_bits(got, S.result(false, groups, 0x7f, stream)) || !(rel > 0 && rel < 5e-4)) {
        std::fprintf(stderr, "%s/%s: Window expert relative RMS vs FP16-scale Q8 %.3e\n",
                     name_of(gu), name_of(down), rel);
        ++g_fail;
    }
}

// One extra output row selects the unpaired kernel without changing any
// weights in the shared prefix. Check all widths, including padded butterflies.
void check_window_projection(int type, int n, int rows, cudaStream_t stream, std::mt19937& rng) {
    const auto weights = random_rows(type, rows + 1, n, rng);
    auto* w = dalloc<uint8_t>(weights.size());
    ck(cudaMemcpy(w, weights.data(), weights.size(), cudaMemcpyHostToDevice), "weights");
    std::vector<float> input(8 * n);
    std::normal_distribution<float> normal;
    for (auto& v : input) v = normal(rng);
    auto* dx = dalloc<float>(input.size());
    ck(cudaMemcpy(dx, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice), "input");
    auto* x = dalloc<uint8_t>(k::native_q8_1_bytes(n, 8));
    k::native_quantize_q8_1(dx, x, n, 8, stream);
    auto* out = dalloc<float>(8 * (rows + 1));
    auto run = [&](int width, int count) {
        k::native_mmvq(type, w, x, out, n, count, width, stream);
        ck(cudaStreamSynchronize(stream), "projection");
        std::vector<float> result(width * count);
        ck(cudaMemcpy(result.data(), out, result.size() * sizeof(float), cudaMemcpyDeviceToHost), "projection output");
        return result;
    };
    for (int t = 1; t <= 8; ++t) {
        const auto ref = run(t, rows + 1);
        const auto got = run(t, rows);
        for (int j = 0; j < t; ++j) {
            if (std::memcmp(ref.data() + j * (rows + 1), got.data() + j * rows, rows * sizeof(float))) {
                std::fprintf(stderr, "%s: Window projection mismatch K=%d T=%d column=%d\n", name_of(type), n, t, j);
                ++g_fail;
                break;
            }
        }
    }
    cudaFree(w); cudaFree(dx); cudaFree(x); cudaFree(out);
}

template<class T>
T* upload(const std::vector<T>& src) {
    auto* p = dalloc<T>(src.size());
    ck(cudaMemcpy(p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

void check_router_pack(cudaStream_t stream, std::mt19937& rng) {
    constexpr int n = 2048, rows = 256;
    std::vector<float> input(9 * n);
    std::normal_distribution<float> normal;
    for (auto& v : input) v = normal(rng);
    std::fill_n(input.begin(), 32, 0.0f);
    std::fill_n(input.begin() + 32, 32, 5000.0f); // Saturate the FP16 sum, not the scale.
    std::vector<uint16_t> weights(n * rows);
    for (auto& v : weights) v = (rng() & 0x807f) | 0x3d00;
    auto* x = upload(input);
    auto* w = upload(weights);
    auto* out = dalloc<float>(9 * rows);
    auto* q = dalloc<uint8_t>(9 * ops::activation_row_bytes(ops::ActivationFormat::q8_1, n));
    for (int t = 1; t <= 9; ++t) { // T=9 uses the disjoint fallback.
        const ops::F32Rows f{x, t, n, n};
        const ops::BF16Rows b{w, rows, n, n};
        const ops::F32Output y{out, t, rows, rows};
        const auto a = ops::Q8Output::compact(q, t, n);
        auto run = [&](bool fused) {
            const size_t qb = t * a.row_bytes, bytes = t * rows * sizeof(float);
            ck(cudaMemsetAsync(out, fused ? 0xff : 0, bytes, stream), "clear scores");
            ck(cudaMemsetAsync(q, fused ? 0xff : 0, qb, stream), "clear activation");
            if (fused) ops::project_expert_router(f, b, y, a, stream);
            else {
                ops::quantize_for_projection(f, a, stream);
                ops::project(f, b, y, stream);
            }
            ck(cudaStreamSynchronize(stream), "router and pack");
            std::vector<uint8_t> image(bytes + qb);
            ck(cudaMemcpy(image.data(), out, bytes, cudaMemcpyDeviceToHost), "scores");
            ck(cudaMemcpy(image.data() + bytes, q, qb, cudaMemcpyDeviceToHost), "expert input");
            return image;
        };
        if (run(false) != run(true)) {
            std::fprintf(stderr, "Router scores or expert input mismatch at T=%d\n", t);
            ++g_fail;
        }
    }
    cudaFree(x); cudaFree(w); cudaFree(out); cudaFree(q);
}

// Compare all three fused results before SwiGLU can mask a projection error.
void check_shared_projections(cudaStream_t stream, std::mt19937& rng) {
    constexpr int n = 2048, h = 512;
    auto split = [&](int rows, int cols) {
        auto w = random_rows(8, rows, cols, rng);
        std::vector<uint8_t> packed(w.size());
        k::native_q8_0_pack_host(w.data(), packed.data(), cols, rows);
        return ops::QuantWeightRows{upload(packed), 8, rows, cols, w.size() / rows, ops::WeightLayout::q8_split};
    };
    std::vector<float> input(8 * n);
    std::normal_distribution<float> normal;
    for (auto& v : input) v = normal(rng);
    std::vector<uint16_t> logits(n);
    for (auto& v : logits) v = (rng() & 0x807f) | 0x3d00;
    const ops::SharedExpertWeights w{split(h, n), split(h, n), split(n, h), {upload(logits), 1, n, n}};
    auto* x = upload(input);
    auto* q = dalloc<uint8_t>(k::native_q8_1_bytes(n, 8));
    auto* hidden = dalloc<uint8_t>(k::native_q8_1_bytes(h, 8));
    auto* output = dalloc<float>(8 * n);
    auto* tmp = dalloc<float>(8 * (2 * h + 1));
    k::native_quantize_q8_1(x, q, n, 8, stream);
    for (int t = 1; t <= 8; ++t) {
        const ops::F32Rows f{x, t, n, n};
        const auto a = ops::Q8Rows::compact(q, t, n);
        const ops::SharedExpertScratch y{{tmp, t, h, h}, {tmp + t * h, t, h, h},
                                         {tmp + t * 2 * h, t, 1, 1}, ops::Q8Output::compact(hidden, t, h)};
        auto read = [&] {
            std::vector<float> v(t * (2 * h + 1));
            ck(cudaStreamSynchronize(stream), "shared projections");
            ck(cudaMemcpy(v.data(), tmp, v.size() * sizeof(float), cudaMemcpyDeviceToHost), "shared results");
            return v;
        };
        ops::project(a, w.gate, y.gate, stream);
        ops::project(a, w.up, y.up, stream);
        ops::project(f, w.scale, y.scale, stream);
        const auto ref = read();
        ck(cudaMemsetAsync(tmp, 0xff, ref.size() * sizeof(float), stream), "poison shared scratch");
        ops::project_shared_expert(f, a, w, y, {output, t, n, n}, stream);
        if (!same_bits(ref, read())) {
            std::fprintf(stderr, "Shared projections differ at T=%d\n", t);
            ++g_fail;
        }
    }
    for (auto a : {w.gate, w.up, w.down}) cudaFree(const_cast<void*>(a.data));
    cudaFree(const_cast<uint16_t*>(w.scale.data));
    cudaFree(x); cudaFree(q); cudaFree(hidden); cudaFree(output); cudaFree(tmp);
}

// The new H15 path is not a parity implementation of Q8 H. Check its decoded arithmetic
// against double accumulation on the exact Q8 X it consumes, without copying the H15 encoder.
void check_high_h_reference(Setup& S, int64_t H, int64_t FF, cudaStream_t stream, std::mt19937& rng) {
    // Sample both sides of the 64-entry tile boundary, plus the group after an empty one.
    constexpr int base = 17;
    const auto groups = S.plan_sizes({65, 0, 1}, base, rng);
    const auto got = S.result(true, groups, 0x7f, stream);
    std::vector<uint8_t> xq((size_t) S.T * (H / 32) * 36);
    ck(cudaMemcpy(xq.data(), S.xq8, xq.size(), cudaMemcpyDeviceToHost), "reference Q8 X");
    std::vector<int32_t> tokens(S.active_hi);
    ck(cudaMemcpy(tokens.data(), S.tok, tokens.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "reference tokens");
    float* dw = dalloc<float>((size_t) 3 * FF * H);
    std::vector<float> w((size_t) 3 * FF * H), x((size_t) H), h((size_t) FF);
    double e2 = 0, r2 = 0;
    int loaded_group = -1;
    for (const int e : {base, base + 63, base + 64, base + 65}) {
        const int group = e == base + 65 ? 2 : 0;
        if (group != loaded_group) {
            const auto* blob = S.blobs + S.slot * group;
            k::iq_dequant_f32(S.L.gu_type, blob, 2 * FF * H, dw, stream);
            k::iq_dequant_f32(S.L.d_type, blob + S.L.down_off, H * FF, dw + 2 * FF * H, stream);
            ck(cudaStreamSynchronize(stream), "reference dequant");
            ck(cudaMemcpy(w.data(), dw, w.size() * sizeof(float), cudaMemcpyDeviceToHost), "reference weights");
            loaded_group = group;
        }
        for (int64_t j = 0; j < H; ++j) {
            const uint8_t* q = xq.data() + ((size_t) tokens[e] * (H / 32) + j / 32) * 36;
            float scale;
            std::memcpy(&scale, q, 4);
            x[j] = scale * (float) (int8_t) q[4 + j % 32];
        }
        for (int64_t f = 0; f < FF; ++f) {
            double g = 0, u = 0;
            for (int64_t j = 0; j < H; ++j) {
                g += (double) w[f * H + j] * x[j];
                u += (double) w[(FF + f) * H + j] * x[j];
            }
            h[f] = (float) ((g / (1.0 + std::exp(-g))) * u);
        }
        for (int64_t j = 0; j < H; ++j) {
            double ref = 0;
            for (int64_t f = 0; f < FF; ++f) ref += (double) w[2 * FF * H + j * FF + f] * h[f];
            const double actual = got[(size_t) S.dst_h[e] * H + j];
            e2 += (actual - ref) * (actual - ref);
            r2 += ref * ref;
        }
    }
    cudaFree(dw);
    const double rel = std::sqrt(e2 / r2);
    std::printf("H15 double reference relative RMS %.3e\n", rel);
    if (!std::isfinite(rel) || rel > 5e-4) ++g_fail;
}

void check(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng) {
    const int tokens = 40, kpt = 8;   // cap 320 entries
    if (!k::native_expert_i8_supported(k::native_expert_layout(gu, dt, H, FF))) {
        std::fprintf(stderr, "%s/%s: required format is not supported\n", name_of(gu), name_of(dt));
        ++g_fail;
        return;
    }
    Setup S(gu, dt, H, FF, tokens, kpt, 3, rng, s);
    if (k::native_expert_i8_high_h(S.L)) check_high_h_reference(S, H, FF, s, rng);
    // The launch uses its capacity for tile sizing. These plans cover an
    // empty group, the one- and two-tile boundaries and a group after a gap.
    const std::vector<std::vector<int>> plans = {{0}, {1, 0, 31, 32, 33, 47, 0, 48, 49},
                                                {47, 48, 49, 0, 63, 64}, {130, 5}, {128, 129, 17}};
    double worst = 0;
    for (const auto& sizes : plans) {
        const auto groups = S.plan_sizes(sizes, 9, rng);
        const auto ref = S.result(false, groups, 0x00, s);
        const auto a = S.result(true, groups, 0x00, s);
        const auto b = S.result(true, groups, 0x7f, s);
        const double rel = scatter_error(S, ref, a);
        bool fail = !same_bits(a, b) || !std::isfinite(rel);
        worst = std::max(worst, rel);
        if (!k::native_expert_i8_high_h(S.L) && rel > 5e-3) fail = true;
        if (fail) {
            std::fprintf(stderr, "%s/%s: %d groups, %d active entries failed (relative RMS %.3e)\n",
                         name_of(gu), name_of(dt), groups, S.active_hi - S.active_lo, rel);
            ++g_fail;
        }
    }
    std::printf("%s/%s: %zu plans, worst relative RMS vs Q8_1 %.3e\n", name_of(gu), name_of(dt), plans.size(), worst);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(20261112);
    for (int type : {16, 17, 18, 21, 22}) {
        const auto partial = k::native_expert_layout(18, type, 2048, 128);
        if (k::native_expert_i8_supported(partial)) ++g_fail;
        check(18, type, 2048, 512, stream, rng);
    }
    check(18, 20, 2048, 512, stream, rng);
    check(18, 42, 2048, 512, stream, rng);
    for (int type : {16, 17, 18, 21, 22}) check_window_expert(type, type, stream, rng);
    for (int type : {12, 13, 14, 23}) {
        check_window_projection(type, 4096, 2048, stream, rng);
        if (type != 14) check_window_projection(type, 2048, 4096, stream, rng);
    }
    check_window_expert(18, 21, stream, rng);
    check_shared_projections(stream, rng);
    check_router_pack(stream, rng);
    ck(cudaStreamDestroy(stream), "destroy stream");
    return g_fail != 0;
}
