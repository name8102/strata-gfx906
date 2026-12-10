// src/kernels/qsa_select_bench.cpp - the prompt path's QSA selection (qsa_select.hpp) timed per stage, block scores
// (the warp kernel and the fast one: tensor cores, or the FP32 tiled kernel on CUDA below sm_80) and top-k, for a batch of consecutive queries at a given context, and
// the two scorers compared: score difference and how many selections differ (GPU, synthetic, no model).
// Usage: qsa_select_bench [context=131072] [queries=256] [reps=10] [capacity_cells]
// capacity_cells (the engine's --max-context): the score buffers and the top-k dispatch follow the CAPACITY
// (max_blocks = capacity / 4 + 2), the work follows the context. Default: capacity = context (max_blocks = ctx / 4 + 1).
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 131072;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 256;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t capacity = argc > 4 ? std::atoll(argv[4]) : 0;
    const int64_t max_blocks = capacity > 0 ? capacity / 4 + 2 : ctx / 4 + 1, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    // keys with a shared direction plus noise, so the scores have a spread like a real indexer's
    std::vector<float> dir(128), pooled((size_t) (max_blocks * 128)), dead(128), q((size_t) (nq * 512));
    for (auto& x : dir) x = nd(rng);
    for (int64_t b = 0; b < max_blocks; ++b) {
        const float a = nd(rng);
        for (int d = 0; d < 128; ++d) pooled[(size_t) (b * 128 + d)] = 0.5f * a * dir[d] + nd(rng);
    }
    for (auto& x : dead) x = nd(rng);
    for (int64_t i = 0; i < nq; ++i)
        for (int d = 0; d < 512; ++d) q[(size_t) (i * 512 + d)] = 0.2f * dir[d % 128] + 0.1f * nd(rng);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {   // qsa_step_fill's arithmetic (kept here so the bench links only qsa_select)
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    auto* d_pooled = up(pooled);
    const float* d_dead = up(dead);
    auto* d_q = up(q);
    const int32_t* d_steps = up(steps);
    float *sc_old = nullptr, *sc_new = nullptr;
    int32_t *ids_old = nullptr, *ids_new = nullptr;
    ck(cudaMalloc(&sc_old, (size_t) (nq * max_blocks) * 4), "malloc");
    ck(cudaMalloc(&sc_new, (size_t) (nq * max_blocks) * 4), "malloc");
    ck(cudaMalloc(&ids_old, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_new, (size_t) (nq * cap) * 4), "malloc");
    const int64_t active = steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)] + 1;
    if (std::getenv("QSA_BENCH_DECODE")) {   // a decode window's call: no block count (block_scores_multi_kernel)
        const bool long_path = std::getenv("QSA_BENCH_LONG") != nullptr;
        int32_t* multi = nullptr;
        const auto scratch = k::qsa_topk_multi_scratch_ints(nq);
        if (scratch) ck(cudaMalloc(&multi, (size_t) scratch * sizeof(int32_t)), "multi scratch");
        auto run_score = [&] {
            if (long_path) k::qsa_block_scores_long(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_old, nullptr, -1);
            else k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_old, nullptr, -1);
        };
        auto run_topk = [&] {
            if (long_path) k::qsa_block_topk_long(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, nullptr, -1, multi);
            else k::qsa_block_topk(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, nullptr, -1);
        };
        auto run_dec = [&] { run_score(); run_topk(); };
        run_dec();
        ck(cudaDeviceSynchronize(), "sync");
        cudaEvent_t a0, a1;
        cudaEventCreate(&a0); cudaEventCreate(&a1);
        cudaEventRecord(a0);
        for (int r = 0; r < reps; ++r) run_dec();
        cudaEventRecord(a1); cudaEventSynchronize(a1);
        float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
        std::vector<float> h((size_t) (nq * max_blocks));
        ck(cudaMemcpy(h.data(), sc_old, h.size() * 4, cudaMemcpyDeviceToHost), "down");
        unsigned long long x = 1469598103934665603ull;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t nbid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
            for (int64_t j = 0; j <= nbid; ++j) { uint32_t u; std::memcpy(&u, &h[(size_t) (i * max_blocks + j)], 4); x = (x ^ u) * 1099511628211ull; }
        }
        const double gb = (double) active * 512.0 / 1e9;
        std::printf("decode scores+topk ctx %lld, %lld queries: %.1f us (%.0f GB/s of pooled keys), hash %016llx\n", (long long) ctx,
                    (long long) nq, 1e3 * ms / reps, gb / (ms / reps / 1e3), x);
        // Compare the window with the original scorer and canonical top-k. Compare only live
        // scores and IDs: neither kernel promises the contents of capacity padding.
        k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_new, nullptr, -1);
        k::qsa_block_topk_ref(sc_new, d_steps, nq, max_blocks, cap, s, ids_new, nullptr);
        std::vector<float> ref(h.size());
        std::vector<int32_t> old_ids((size_t) (nq * cap)), new_ids(old_ids.size());
        ck(cudaMemcpy(ref.data(), sc_new, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "reference scores");
        ck(cudaMemcpy(old_ids.data(), ids_old, old_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "window ids");
        ck(cudaMemcpy(new_ids.data(), ids_new, new_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "reference ids");
        double max_err = 0.0, peak = 0.0;
        int64_t changed = 0, width = 0;
        bool finite = true;
        for (int64_t i = 0; i < nq; ++i) {
            const auto* step = steps.data() + i * k::kStepCount;
            if (step[k::kStepNKv] % s.idx_block != 0) {
                const size_t tail = (size_t) (i * max_blocks + step[k::kStepNBid]);
                finite &= h[tail] == ref[tail];
            }
            for (int64_t b = 0; b < step[k::kStepNBid]; ++b) {
                const size_t j = (size_t) (i * max_blocks + b);
                finite &= std::isfinite(h[j]);
                max_err = std::max(max_err, std::abs((double) h[j] - ref[j]));
                peak = std::max(peak, std::abs((double) ref[j]));
            }
            const int32_t* a = old_ids.data() + i * cap;
            const int32_t* b = new_ids.data() + i * cap;
            const int64_t w = step[k::kStepWidth];
            std::vector<int32_t> diff;
            std::set_symmetric_difference(a, a + w, b, b + w, std::back_inserter(diff));
            changed += (int64_t) diff.size() / 2;
            width += w;
        }
        const double relative = peak > 0.0 ? max_err / peak : max_err;
        const bool pass = finite && relative <= 3e-4 && changed <= width * 0.002;
        std::printf("%s decode vs warp/reference: normalized max error %.3g, selected cells differing %lld/%lld (%.4f%%)\n",
                    pass ? "PASS" : "FAIL", relative, (long long) changed, (long long) width,
                    width > 0 ? 100.0 * (double) changed / (double) width : 0.0);
        return pass ? 0 : 1;
    }
    auto run_old = [&] { k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_old, nullptr, active); };
    // A backend without a tiled scorer times only the warp scorer and top-k.
    const bool have_tc = k::qsa_block_scores_tc(d_pooled, d_dead, d_q, d_steps, 1, max_blocks, s, sc_new, nullptr, active);
    auto run_new = [&] {
        if (!k::qsa_block_scores_tc(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_new, nullptr, active)) {
            std::fprintf(stderr, "tc scorer refused\n");
            std::exit(2);
        }
    };
    run_old();
    if (have_tc) run_new();
    else ck(cudaMemcpy(sc_new, sc_old, (size_t) (nq * max_blocks) * 4, cudaMemcpyDeviceToDevice), "copy");
    k::qsa_block_topk_ref(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, nullptr);
    k::qsa_block_topk(sc_new, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
    int32_t* ids_reg = nullptr;   // the register top-k on the OLD scores: must equal the reference exactly
    ck(cudaMalloc(&ids_reg, (size_t) (nq * cap) * 4), "malloc");
    k::qsa_block_topk(sc_old, d_steps, nq, max_blocks, cap, s, ids_reg, nullptr, active);
    ck(cudaDeviceSynchronize(), "warm");
    // compare
    std::vector<float> a((size_t) (nq * max_blocks)), b(a.size());
    std::vector<int32_t> ia((size_t) (nq * cap)), ib(ia.size());
    ck(cudaMemcpy(a.data(), sc_old, a.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(b.data(), sc_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
    if (std::getenv("QSA_BENCH_HASH")) {   // the fast scorer's bytes (compare STRATA_SELECT_SIMT=1 and =2)
        unsigned long long h = 1469598103934665603ull;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t nbid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
            for (int64_t j = 0; j < nbid; ++j) {
                uint32_t u;
                std::memcpy(&u, &b[(size_t) (i * max_blocks + j)], 4);
                h = (h ^ u) * 1099511628211ull;
            }
        }
        std::printf("fast scores hash %016llx\n", h);
    }
    ck(cudaMemcpy(ia.data(), ids_old, ia.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(ib.data(), ids_new, ib.size() * 4, cudaMemcpyDeviceToHost), "down");
    std::vector<int32_t> ir(ia.size());
    ck(cudaMemcpy(ir.data(), ids_reg, ir.size() * 4, cudaMemcpyDeviceToHost), "down");
    int64_t reg_same = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
        reg_same += std::equal(ia.begin() + i * cap, ia.begin() + i * cap + w, ir.begin() + i * cap);
    }
    double max_rel = 0, sum_rel = 0, n_rel = 0;
    int64_t same_sel = 0, cells_diff = 0, cells_all = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        for (int64_t j = 0; j <= st[k::kStepNBid]; ++j) {
            const double x = a[(size_t) (i * max_blocks + j)], y = b[(size_t) (i * max_blocks + j)];
            const double r = std::fabs(x - y) / std::max(1e-6, std::fabs(x));
            max_rel = std::max(max_rel, r);
            sum_rel += r;
            n_rel += 1;
        }
        const int64_t w = st[k::kStepWidth];
        std::vector<int32_t> x(ia.begin() + i * cap, ia.begin() + i * cap + w), y(ib.begin() + i * cap, ib.begin() + i * cap + w);
        same_sel += x == y;
        std::vector<int32_t> d;
        std::set_symmetric_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(d));
        cells_diff += (int64_t) d.size() / 2;
        cells_all += w;
    }
    // accuracy against an FP64 host reference on a sample (blocks below n_bid; the tail block is the warp kernel's own
    // arithmetic in both scorers). Gate, as the prompt-attention harness's: the scorer under test is no worse than 4x
    // the warp kernel's error, floored at 1e-5 of the score scale.  The floor is the fast scorer's own: measured against the FP64
    // reference it sits at 1.0e-6 of the scale (RTX 5070 sm_120, ctx 32K: 0.99e-6, which a 1e-6 floor failed by rounding; 131K: 0.97e-6)
    // against the warp kernel's 7e-8, i.e. FP32-accumulated TF32-split products; 1e-5 keeps ten times that margin and is still
    // two orders below a plain single-TF32 product (~1e-3), which is the error this gate exists to catch.
    double err_old = 0, err_new = 0, scale = 0;
    {
        std::mt19937 srng(11);
        const int64_t nqs = std::min<int64_t>(nq, 32);
        for (int64_t qs = 0; qs < nqs; ++qs) {
            const int64_t i = qs * nq / nqs;
            const int64_t nbid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
            if (nbid <= 0) continue;
            for (int sidx = 0; sidx < 1024; ++sidx) {
                const int64_t j = sidx < 64 ? std::min<int64_t>(nbid - 1, sidx) : (int64_t) (srng() % (uint64_t) nbid);
                double ref = 0;
                for (int h = 0; h < 4; ++h) {
                    double d = 0;
                    for (int c = 0; c < 128; ++c) d += (double) q[(size_t) (i * 512 + h * 128 + c)] * (double) pooled[(size_t) (j * 128 + c)];
                    ref += d > 0 ? d : 0;
                }
                scale = std::max(scale, std::fabs(ref));
                err_old = std::max(err_old, std::fabs(ref - (double) a[(size_t) (i * max_blocks + j)]));
                err_new = std::max(err_new, std::fabs(ref - (double) b[(size_t) (i * max_blocks + j)]));
            }
        }
    }
    double precision_floor = 1e-5;
#if defined(STRATA_HIP_GFX906)
    // SIMT=3 deliberately rounds each input once to binary16, not TF32-split.
    precision_floor = 3e-4;
#endif
    const bool acc_ok = !have_tc || (err_new <= std::max(4.0 * err_old, precision_floor * scale) &&
                                     (precision_floor == 1e-5 || cells_diff <= cells_all * 0.002));
    // time
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "create start event");
    ck(cudaEventCreate(&e1), "create stop event");
    auto timed = [&](auto f) {
        ck(cudaEventRecord(e0), "start time");
        for (int r = 0; r < reps; ++r) f();
        ck(cudaEventRecord(e1), "stop time");
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed time");
        return ms / reps;
    };
    const float t_old = timed(run_old), t_new = have_tc ? timed(run_new) : t_old;
    const float t_tk = timed([&] { k::qsa_block_topk_ref(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, nullptr); });
    const float t_tk2 = timed([&] { k::qsa_block_topk(sc_old, d_steps, nq, max_blocks, cap, s, ids_reg, nullptr, active); });
    std::printf("top-k %.3f -> %.3f ms (%.1fx), register top-k identical to the reference %lld/%lld\n", t_tk, t_tk2,
                t_tk / t_tk2, (long long) reg_same, (long long) nq);
    std::printf("%s accuracy vs FP64 (score scale %.3g): warp kernel max err %.3g, fast scorer max err %.3g (%.2g of scale)\n",
                !have_tc ? "SKIP" : acc_ok ? "PASS" : "FAIL", scale, err_old, err_new, scale > 0 ? err_new / scale : 0.0);
    if (!have_tc) std::printf("fast scorer not available on this device: warp scorer %.3f ms, top-k %.3f ms (%.0f%% of the two)\n", t_old, t_tk2, 100.0 * t_tk2 / (t_old + t_tk2));
    std::printf("ctx %lld, %lld queries x %lld blocks: scores %.3f -> %.3f ms (%.1fx), top-k %.3f ms; score rel diff "
                "mean %.2g max %.2g; selections identical %lld/%lld, cells differing %.4f%%\n", (long long) ctx,
                (long long) nq, (long long) active, t_old, t_new, t_old / t_new, t_tk, sum_rel / std::max(1.0, n_rel),
                max_rel, (long long) same_sel, (long long) nq, cells_all ? 100.0 * (double) cells_diff / (double) cells_all : 0.0);
#ifdef STRATA_QSA_SCORE_BENCH
    if (std::getenv("QSA_BENCH_PACK_PROBE")) {
        const auto full_blocks = active - 1;
        uint32_t *pk = nullptr, *pq = nullptr;
        ck(cudaMalloc(&pk, full_blocks * 128 * 2), "packed keys");
        ck(cudaMalloc(&pq, nq * 512 * 2), "packed queries");
        auto pack = [&] { k::qsa_pack_score_operands(d_pooled, d_q, full_blocks, nq, pk, pq, nullptr); };
        pack();
        ck(cudaDeviceSynchronize(), "warm pack");
        const float pack_ms = timed(pack);
        std::printf("pack FP16 %lld keys + %lld queries: %.3f ms (once on the provided extent)\n",
                    (long long)full_blocks, (long long)nq, pack_ms);
        auto compare = [&](const char* label, bool packed, bool prefetch, int64_t rows, int64_t reach, bool time_it, bool narrow = false) {
            auto candidate = [&] { k::qsa_score_tile_probe(d_dead, d_pooled, d_q, packed ? pk : nullptr,
                packed ? pq : nullptr, d_steps, rows, max_blocks, reach, sc_old, prefetch, narrow); };
            candidate();
            ck(cudaGetLastError(), "candidate");
            k::qsa_block_topk(sc_old, d_steps, rows, max_blocks, cap, s, ids_old, nullptr, reach);
            ck(cudaMemcpy(a.data(), sc_old, rows * max_blocks * sizeof(float), cudaMemcpyDeviceToHost), "candidate scores");
            ck(cudaMemcpy(ia.data(), ids_old, rows * cap * sizeof(int32_t), cudaMemcpyDeviceToHost), "candidate IDs");
            int64_t score_diff_rows = 0, id_diff_rows = 0;
            for (int64_t r = 0; r < rows; ++r) {
                const auto* st = steps.data() + r * k::kStepCount;
                const auto ns = st[k::kStepNBid] + 1;  // also compare the tail, even when it is not selected
                const auto ni = st[k::kStepWidth];
                score_diff_rows += std::memcmp(a.data() + r * max_blocks, b.data() + r * max_blocks, ns * sizeof(float)) != 0;
                id_diff_rows += std::memcmp(ia.data() + r * cap, ib.data() + r * cap, ni * sizeof(int32_t)) != 0;
            }
            std::printf("%s %s%s%s: %.3f ms, score/ID rows differing %lld/%lld of %lld\n", label,
                        narrow ? "16x128" : "32x128", packed ? " packed" : " inline", prefetch ? " prefetch" : " no prefetch",
                        time_it ? timed(candidate) : 0.f, (long long)score_diff_rows, (long long)id_diff_rows, (long long)rows);
            return score_diff_rows == 0 && id_diff_rows == 0;
        };
        bool ok = true;
        for (bool packed : {false, true})
            for (bool prefetch : {false, true})
                if (packed || prefetch) ok &= compare("random", packed, prefetch, nq, active, true);
        ok &= compare("random", true, true, nq, active, true, true);

        // Exercise the conversion rather than just score tolerance on Gaussian inputs.
        // Probe partial query/key tiles, FP16 range, rounding ties, subnormals and IEEE specials.
        constexpr float edges[] = {-65520.f, 65520.f, -65504.f, 65504.f, 0x1.002p0f, 0x1.006p0f,
            0x1p-24f, -0x1p-25f, 0.f, -0.f, std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
        constexpr int ne = std::size(edges);
        for (int i = 0; i < 128; ++i) pooled[i] = edges[i % ne];
        for (int i = 0; i < 512; ++i) q[i] = edges[(i + 5) % ne];
        ck(cudaMemcpy(d_pooled, pooled.data(), 128 * sizeof(float), cudaMemcpyHostToDevice), "edge key");
        ck(cudaMemcpy(d_q, q.data(), 512 * sizeof(float), cudaMemcpyHostToDevice), "edge query");
        pack();
        const int64_t edge_rows = nq > 1 ? nq - 1 : nq;
        const int64_t edge_reach = steps[(edge_rows - 1) * k::kStepCount + k::kStepNBid] + 1;
        k::qsa_block_scores_tc(d_pooled, d_dead, d_q, d_steps, edge_rows, max_blocks, s, sc_new, nullptr, edge_reach);
        k::qsa_block_topk(sc_new, d_steps, edge_rows, max_blocks, cap, s, ids_new, nullptr, edge_reach);
        ck(cudaMemcpy(b.data(), sc_new, edge_rows * max_blocks * sizeof(float), cudaMemcpyDeviceToHost), "edge baseline scores");
        ck(cudaMemcpy(ib.data(), ids_new, edge_rows * cap * sizeof(int32_t), cudaMemcpyDeviceToHost), "edge baseline selection");
        for (bool packed : {false, true})
            for (bool prefetch : {false, true})
                if (packed || prefetch) ok &= compare("clamp", packed, prefetch, edge_rows, edge_reach, false);
        ok &= compare("clamp", true, true, edge_rows, edge_reach, false, true);
        ck(cudaFree(pk), "free packed keys");
        ck(cudaFree(pq), "free packed queries");
        if (!ok) return 1;
    }
#endif
    return acc_ok && reg_same == nq ? 0 : 1;
}
