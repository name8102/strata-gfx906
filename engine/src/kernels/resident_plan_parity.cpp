// src/kernels/resident_plan_parity.cpp - the verify window's device-built expert plan (#783 PR-e: the parallel
// grouping and the prefix scan that replaced thread 0's serial pass) against a host replay of its contract:
// distinct experts in routing order, each with its entries ascending, `ptr[g]` = the expert's slot, counts / start /
// dst / tok / start2 in the host pool's layout.
//
// n = 1..80 entries (a window of up to kVerifyMaxT tokens x 10 experts), ids drawn from pools of 3..512 experts so
// duplicates run from "every entry the same expert" to "all distinct", with and without a slot table (`slot_off`).
// Both modes are run: with a `skip` word (ring when the plan was built, 0 when an expert was not resident - and
// then the plan is untouched) and without one (the all-resident graph: a non-resident expert gives an empty plan and
// sets *plan_err).
// Every word of the plan the host pool would read is compared with memcmp. GPU, synthetic, no model.
#include "strata/core/device_hits_plan.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
#if defined(STRATA_HIP_GFX906)
bool route_plan_parity(bool from_logits) {
    if (!k::route_and_plan_256x8_supported()) return true;
    constexpr int ne = 256, top = 8, max_n = 8;
    constexpr long long cap = k::kVerifyMaxT * top;
    constexpr size_t np = ((6 + 3 * cap) & ~1ll) + 5 * cap + 16;
    constexpr size_t ni = max_n * top;
    const auto* base = reinterpret_cast<const uint8_t*>(uintptr_t(0x40000000));
    int32_t *ids, *res, *plan;
    unsigned long long* offsets;
    float *logits, *weights;
    uint32_t* error;
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "stream");
    ck(cudaMalloc(&ids, ni * 4), "ids"); ck(cudaMalloc(&weights, ni * 4), "weights");
    ck(cudaMalloc(&res, ne * 4), "res"); ck(cudaMalloc(&offsets, ne * 8), "offsets");
    ck(cudaMalloc(&plan, np * 4), "plan"); ck(cudaMalloc(&logits, max_n * ne * 4), "logits");
    ck(cudaMalloc(&error, 4), "error");
    std::vector<int32_t> hr(ne), initial_ids(ni);
    std::vector<float> hl(max_n * ne), initial_weights(ni, 1.0f);
    std::vector<unsigned long long> ho(ne);
    for (int i = 0; i < ne; ++i) {
        hr[i] = (i * 37 + 11) % ne;
        ho[i] = i * 1232ull + (i % 7) * 64;
    }
    for (size_t i = 0; i < ni; ++i) initial_ids[i] = (int32_t) (i % top);
    ck(cudaMemcpy(offsets, ho.data(), ne * 8, cudaMemcpyHostToDevice), "offsets");
    auto run = [&](bool fused, int n, bool table) {
        const auto* off = table ? offsets : nullptr;
        if (fused) k::route_and_plan_256x8(logits, ids, weights, n, res, base, off, 4096, plan, cap, stream, error, from_logits);
        else {
#if defined(STRATA_Q4_OPT)
            if (from_logits) k::native_router_topk_logits(logits, ids, weights, n, stream);
            else
#endif
#if defined(STRATA_Q4_OPT)
            if (from_logits) k::native_router_topk_logits(logits, ids, weights, n, stream);
            else
#endif
            k::router_top10(logits, n, ne, top, ids, weights, stream);
            k::resident_plan(ids, n * top, top, res, ne, base, off, 4096, plan, cap, nullptr, 0, stream, error);
        }
    };
    struct Snapshot {
        int32_t ids[ni], plan[np];
        float w[ni];
        uint32_t err;
    };
    auto snap = [&](bool fused, int n, int pattern) {
        ck(cudaMemcpy(ids, initial_ids.data(), ni * 4, cudaMemcpyHostToDevice), "reset ids");
        ck(cudaMemcpy(weights, initial_weights.data(), ni * 4, cudaMemcpyHostToDevice), "reset weights");
        ck(cudaMemsetAsync(plan, 0xab, np * 4, stream), "reset plan");
        ck(cudaMemsetAsync(error, 0, 4, stream), "reset error");
        run(fused, n, pattern % 2 == 0);
        ck(cudaStreamSynchronize(stream), "sync");
        Snapshot result{};
        ck(cudaMemcpy(result.ids, ids, ni * 4, cudaMemcpyDeviceToHost), "get ids");
        ck(cudaMemcpy(result.w, weights, ni * 4, cudaMemcpyDeviceToHost), "get weights");
        ck(cudaMemcpy(result.plan, plan, np * 4, cudaMemcpyDeviceToHost), "get plan");
        ck(cudaMemcpy(&result.err, error, 4, cudaMemcpyDeviceToHost), "get error");
        return result;
    };
    std::mt19937 rng(1249);
    std::normal_distribution<float> nd;
    int bad = 0;
    for (int n = 1; n <= max_n; ++n) {
        for (int i = 0; i < 36; ++i) {
            for (auto& x : hl) x = 4 * nd(rng);
            if (i == 0) for (auto& x : hl) x = 0.0f; // identical experts across all rows
            if (i == 1) for (size_t j = 0; j < hl.size(); ++j) hl[j] = j % 11 < 3 ? NAN : 0.5f;
            if (i == 2) for (int j = 0; j < ne; ++j) hl[j] = -INFINITY;
            if (i == 3) hl[ne - 1] = INFINITY;
            if (i == 4) for (size_t j = 0; j < hl.size(); ++j) hl[j] = (j & 7) ? 0.0f : -0x1p-18f;
            if (i == 5) hl[4] = 100.0f; // known miss
            auto rr = hr;
            if (i == 5) rr[4] = -1;
            ck(cudaMemcpy(res, rr.data(), ne * 4, cudaMemcpyHostToDevice), "res");
            ck(cudaMemcpy(logits, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice), "logits");
            const Snapshot ref = snap(false, n, i), fused = snap(true, n, i);
            if (std::memcmp(ref.ids, fused.ids, ni * 4) || std::memcmp(ref.w, fused.w, ni * 4) ||
                std::memcmp(ref.plan, fused.plan, np * 4) || ref.err != fused.err || ((i == 5) != (fused.err == 1))) {
                ++bad;
                std::fprintf(stderr, "route/plan differs at n=%d pattern=%d: ids=%d weights=%d plan=%d err=%u/%u\n", n, i,
                             std::memcmp(ref.ids, fused.ids, ni * 4), std::memcmp(ref.w, fused.w, ni * 4),
                             std::memcmp(ref.plan, fused.plan, np * 4), ref.err, fused.err);
            }
        }
    }
    std::printf("route_and_plan_256x8 (%s): %d cases, %d failures\n", from_logits ? "selected logits" : "full softmax", max_n * 36, bad);
    if (std::getenv("STRATA_BENCH_ROUTE_PLAN") && bad == 0) {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "event"); ck(cudaEventCreate(&b), "event");
        for (int n : {1, 2, 4, 8}) {
            float us[2];
            for (int f = 0; f < 2; ++f) {
                for (int i = 0; i < 20; ++i) run(f, n, true);
                ck(cudaEventRecord(a, stream), "start event");
                for (int i = 0; i < 1000; ++i) run(f, n, true);
                ck(cudaEventRecord(b, stream), "stop event");
                ck(cudaEventSynchronize(b), "event sync");
                ck(cudaEventElapsedTime(&us[f], a, b), "elapsed");
            }
            std::printf("route + plan T=%d: %.2f -> %.2f us (%.2fx)\n", n, us[0], us[1], us[0] / us[1]);
        }
        ck(cudaEventDestroy(a), "destroy event"); ck(cudaEventDestroy(b), "destroy event");
    }
    ck(cudaStreamDestroy(stream), "destroy stream");
    ck(cudaFree(ids), "free"); ck(cudaFree(weights), "free"); ck(cudaFree(res), "free");
    ck(cudaFree(offsets), "free"); ck(cudaFree(plan), "free"); ck(cudaFree(logits), "free"); ck(cudaFree(error), "free");
    return bad == 0;
}
#endif
}  // namespace

int main() {
    const int K = 10, NE = 512;
    const long long capx = (long long) k::kVerifyMaxT * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_words = (size_t) (ptr_off + 4 * capx + capx + 16);
    std::mt19937 rng(783);
    const long long blob = 1337;
    uint8_t* const cache_base = reinterpret_cast<uint8_t*>(uintptr_t(0x40000000));   // never dereferenced

    int32_t *d_ids, *d_res, *d_plan;
    unsigned long long* d_off;
    uint32_t* d_skip;
    ck(cudaMalloc(&d_ids, 256 * 4), "ids");
    ck(cudaMalloc(&d_res, NE * 4), "res");
    ck(cudaMalloc(&d_off, 1024 * 8), "off");
    ck(cudaMalloc(&d_plan, plan_words * 4), "plan");
    ck(cudaMalloc(&d_skip, 4), "skip");
    uint32_t* d_err = nullptr;
    ck(cudaMalloc(&d_err, 4), "err");

    std::vector<int32_t> res(NE);
    for (int e = 0; e < NE; ++e) res[e] = (e * 37 + 11) % 1000;      // distinct slots, not the identity
    std::vector<unsigned long long> off(1024);
    for (int s = 0; s < 1024; ++s) off[s] = (unsigned long long) s * 4096 + (s % 7) * 64;
    ck(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice), "res");
    ck(cudaMemcpy(d_off, off.data(), 1024 * 8, cudaMemcpyHostToDevice), "off");

    int cases = 0, bad = 0;
    for (int n = 1; n <= 80; ++n) {
        for (int variant = 0; variant < 4; ++variant) {
            const int pool = variant == 0 ? 3 : (variant == 1 ? 12 : (variant == 2 ? 40 : 512));
            std::vector<int32_t> ids(n);
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) ((rng() % pool) * (512 / pool));
            const bool use_off = (n + variant) % 2 == 1;
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids");

            // host replay
            std::vector<int32_t> counts = {0, n, 0}, start, dst(n), tok(n);
            std::vector<unsigned long long> ptr;
            std::vector<int> first_seen;     // group -> expert
            for (int i = 0; i < n; ++i) {
                int g = -1;
                for (size_t q = 0; q < first_seen.size(); ++q)
                    if (first_seen[q] == ids[i]) g = (int) q;
                if (g < 0) { first_seen.push_back(ids[i]); g = (int) first_seen.size() - 1; }
            }
            const int groups = (int) first_seen.size();
            counts[0] = groups;
            start.assign(groups + 1, 0);
            int pos = 0;
            for (int g = 0; g < groups; ++g) {
                start[g] = pos;
                ptr.push_back((unsigned long long) (uintptr_t) cache_base +
                              (use_off ? off[res[first_seen[g]]] : (unsigned long long) res[first_seen[g]] * (unsigned long long) blob));
                for (int i = 0; i < n; ++i)
                    if (ids[i] == first_seen[g]) { dst[pos] = i; tok[pos] = i / K; ++pos; }
            }
            start[groups] = n;

            for (int mode = 0; mode < 2; ++mode) {   // 0: general kernel with a skip word, 1: all resident
                ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill");
                ck(cudaMemset(d_skip, 0, 4), "skip0");
                ck(cudaMemset(d_err, 0, 4), "err0");
                k::resident_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx,
                                 mode == 0 ? d_skip : nullptr, 7u, nullptr, d_err);
                ck(cudaDeviceSynchronize(), "sync");
                std::vector<int32_t> plan(plan_words);
                ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "plan");
                uint32_t skip = 0;
                ck(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost), "skipr");
                bool ok = mode == 1 || skip == 7u;
                ok = ok && std::memcmp(plan.data(), counts.data(), 3 * 4) == 0;
                ok = ok && std::memcmp(plan.data() + 4, start.data(), (size_t) (groups + 1) * 4) == 0;
                const int32_t* pdst = plan.data() + 4 + capx + 1;
                ok = ok && std::memcmp(pdst, dst.data(), (size_t) n * 4) == 0;
                ok = ok && std::memcmp(pdst + capx, tok.data(), (size_t) n * 4) == 0;
                ok = ok && std::memcmp(plan.data() + ptr_off, ptr.data(), (size_t) groups * 8) == 0;
                ok = ok && plan[(size_t) (ptr_off + 4 * capx)] == n;
                ++cases;
                if (!ok) {
                    std::printf("    *** n=%d pool=%d %s %s: the plan differs from the host replay ***\n", n, pool,
                                use_off ? "slot_off" : "blob", mode ? "all_resident" : "general");
                    ++bad;
                }
            }
        }
    }

    // a routed expert that is not resident: the general kernel leaves the plan alone and zeroes *skip
    {
        std::vector<int32_t> res2 = res;
        res2[5] = -1;
        ck(cudaMemcpy(d_res, res2.data(), NE * 4, cudaMemcpyHostToDevice), "res2");
        const int32_t ids[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        ck(cudaMemcpy(d_ids, ids, sizeof ids, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill");
        const uint32_t seven = 7;
        ck(cudaMemcpy(d_skip, &seven, 4, cudaMemcpyHostToDevice), "skip7");
        k::resident_plan(d_ids, 10, K, d_res, NE, cache_base, nullptr, blob, d_plan, capx, d_skip, 7u, nullptr, d_err);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<int32_t> plan(plan_words);
        ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "plan");
        uint32_t skip = 99;
        ck(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost), "skipr");
        bool untouched = true;
        for (int32_t w : plan) untouched = untouched && (uint32_t) w == 0xABABABABu;
        ++cases;
        if (skip != 0 || !untouched) {
            std::printf("    *** a non-resident expert: skip=%u untouched=%d (want 0 / 1) ***\n", skip, (int) untouched);
            ++bad;
        }
    }

    // partial-VRAM resident_hits_plan against strata::core::build_device_hits_plan across 0%, 35%, 75%, 100% residency
    for (int pct : {0, 35, 75, 100}) {
        std::vector<int32_t> res_part(NE, -1);
        for (int e = 0; e < NE; ++e) {
            if (pct == 100 || (pct > 0 && (int) (rng() % 100) < pct)) res_part[e] = res[e];
        }
        ck(cudaMemcpy(d_res, res_part.data(), NE * 4, cudaMemcpyHostToDevice), "res_part");
        for (int n : {1, 10, 37, 80}) {
            std::vector<int32_t> ids(n);
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) (rng() % 32) * 5;
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids_part");
            for (int use_off = 0; use_off < 2; ++use_off) {
                std::vector<int32_t> ref_plan(plan_words, 0);
                strata::core::build_device_hits_plan(ids.data(), n, K, res_part.data(), NE, (uintptr_t) cache_base,
                                                     use_off ? off.data() : nullptr, blob, ref_plan.data(), capx);
                ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill_hits");
                k::resident_hits_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx, nullptr);
                ck(cudaDeviceSynchronize(), "sync_hits");
                std::vector<int32_t> got(plan_words);
                ck(cudaMemcpy(got.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "got_hits");
                const int groups = ref_plan[0];
                const int entries = ref_plan[1];
                const int32_t* gdst = got.data() + 4 + capx + 1;
                const int32_t* rdst = ref_plan.data() + 4 + capx + 1;
                bool ok = std::memcmp(got.data(), ref_plan.data(), 3 * 4) == 0 &&
                          std::memcmp(got.data() + 4, ref_plan.data() + 4, (size_t) (groups + 1) * 4) == 0 &&
                          std::memcmp(gdst, rdst, (size_t) entries * 4) == 0 &&
                          std::memcmp(gdst + capx, rdst + capx, (size_t) entries * 4) == 0 &&
                          std::memcmp(got.data() + ptr_off, ref_plan.data() + ptr_off, (size_t) groups * 8) == 0 &&
                          got[(size_t) (ptr_off + 4 * capx)] == entries;
                ++cases;
                if (!ok) {
                    std::printf("    *** resident_hits_plan pct=%d n=%d use_off=%d differs ***\n", pct, n, use_off);
                    ++bad;
                }
            }
        }
    }

    // PR 7310: resident_plan(allow_partial = true) (the autonomous window's primary plan) and peer_plan (the second card's own plan) against
    // the host replay of "group only the resident routed experts, first occurrence first" (strata::core::build_device_hits_plan), across
    // 0%, 35%, 75%, 100% residency.  allow_partial still rings `skip` (the window never waits for a host plan); peer_plan writes the
    // compact arrays the peer's grouped kernel reads: dst = 0..entries-1, tok = entry / k, out_row = the entry's row in the host rows.
    {
        int32_t *d_pstart, *d_pcount, *d_pdst, *d_ptok, *d_prow;
        unsigned long long* d_pptr;
        ck(cudaMalloc(&d_pptr, (capx + 1) * 8), "pptr");
        ck(cudaMalloc(&d_pstart, (capx + 2) * 4), "pstart");
        ck(cudaMalloc(&d_pcount, 4 * 4), "pcount");
        ck(cudaMalloc(&d_pdst, (capx + 1) * 4), "pdst");
        ck(cudaMalloc(&d_ptok, (capx + 1) * 4), "ptok");
        ck(cudaMalloc(&d_prow, (capx + 1) * 4), "prow");
        for (int pct : {0, 35, 75, 100}) {
            std::vector<int32_t> res_part(NE, -1);
            for (int e = 0; e < NE; ++e)
                if (pct == 100 || (pct > 0 && (int) (rng() % 100) < pct)) res_part[e] = res[e];
            ck(cudaMemcpy(d_res, res_part.data(), NE * 4, cudaMemcpyHostToDevice), "res_ap");
            for (int n : {1, 10, 37, 80, (int) capx}) {
                if (n > capx) continue;
                std::vector<int32_t> ids(n);
                for (int i = 0; i < n; ++i) ids[i] = (int32_t) (rng() % (pct == 100 ? 512 : 48)) * (pct == 100 ? 1 : 5);
                ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids_ap");
                for (int use_off = 0; use_off < 2; ++use_off) {
                    std::vector<int32_t> ref_plan(plan_words, 0);
                    strata::core::build_device_hits_plan(ids.data(), n, K, res_part.data(), NE, (uintptr_t) cache_base,
                                                         use_off ? off.data() : nullptr, blob, ref_plan.data(), capx);
                    const int groups = ref_plan[0];
                    const int entries = ref_plan[1];
                    const int32_t* rdst = ref_plan.data() + 4 + capx + 1;
                    // allow_partial
                    ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill_ap");
                    ck(cudaMemset(d_skip, 0, 4), "skip_ap");
                    k::resident_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx, d_skip, 7u, nullptr,
                                     nullptr, true);
                    ck(cudaDeviceSynchronize(), "sync_ap");
                    std::vector<int32_t> got(plan_words);
                    ck(cudaMemcpy(got.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "got_ap");
                    uint32_t skip = 0;
                    ck(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost), "skip_ap_r");
                    const int32_t* gdst = got.data() + 4 + capx + 1;
                    bool ok = skip == 7u && std::memcmp(got.data(), ref_plan.data(), 3 * 4) == 0 &&
                              std::memcmp(got.data() + 4, ref_plan.data() + 4, (size_t) (groups + 1) * 4) == 0 &&
                              std::memcmp(gdst, rdst, (size_t) entries * 4) == 0 &&
                              std::memcmp(gdst + capx, rdst + capx, (size_t) entries * 4) == 0 &&
                              std::memcmp(got.data() + ptr_off, ref_plan.data() + ptr_off, (size_t) groups * 8) == 0 &&
                              got[(size_t) (ptr_off + 4 * capx)] == entries;
                    ++cases;
                    if (!ok) {
                        std::printf("    *** resident_plan allow_partial pct=%d n=%d use_off=%d skip=%u differs ***\n", pct, n, use_off, skip);
                        ++bad;
                    }
                    // peer_plan
                    ck(cudaMemset(d_pstart, 0xAB, (capx + 2) * 4), "fill_pp");
                    ck(cudaMemset(d_pdst, 0xAB, (capx + 1) * 4), "fill_pp2");
                    ck(cudaMemset(d_prow, 0xAB, (capx + 1) * 4), "fill_pp3");
                    k::peer_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_pptr, d_pstart, d_pcount, d_pdst, d_ptok,
                                 d_prow, nullptr);
                    ck(cudaDeviceSynchronize(), "sync_pp");
                    std::vector<int32_t> pstart(capx + 2), pcount(4), pdst(capx + 1), ptok(capx + 1), prow(capx + 1);
                    std::vector<unsigned long long> pptr(capx + 1);
                    ck(cudaMemcpy(pstart.data(), d_pstart, (capx + 2) * 4, cudaMemcpyDeviceToHost), "pstart_r");
                    ck(cudaMemcpy(pcount.data(), d_pcount, 16, cudaMemcpyDeviceToHost), "pcount_r");
                    ck(cudaMemcpy(pdst.data(), d_pdst, (capx + 1) * 4, cudaMemcpyDeviceToHost), "pdst_r");
                    ck(cudaMemcpy(ptok.data(), d_ptok, (capx + 1) * 4, cudaMemcpyDeviceToHost), "ptok_r");
                    ck(cudaMemcpy(prow.data(), d_prow, (capx + 1) * 4, cudaMemcpyDeviceToHost), "prow_r");
                    ck(cudaMemcpy(pptr.data(), d_pptr, (capx + 1) * 8, cudaMemcpyDeviceToHost), "pptr_r");
                    bool pok = pcount[0] == groups && pcount[1] == entries &&
                               std::memcmp(pstart.data(), ref_plan.data() + 4, (size_t) (groups + 1) * 4) == 0 &&
                               std::memcmp(ptok.data(), rdst + capx, (size_t) entries * 4) == 0 &&
                               std::memcmp(prow.data(), rdst, (size_t) entries * 4) == 0 &&
                               std::memcmp(pptr.data(), ref_plan.data() + ptr_off, (size_t) groups * 8) == 0;
                    for (int i = 0; i < entries; ++i) pok = pok && pdst[i] == i;
                    ++cases;
                    if (!pok) {
                        std::printf("    *** peer_plan pct=%d n=%d use_off=%d (groups %d entries %d, got %d / %d) differs ***\n", pct, n, use_off,
                                    groups, entries, pcount[0], pcount[1]);
                        ++bad;
                    }
                }
            }
        }
    }

    // The host may not consume an all-hit doorbell before the next layer publishes.
    // Both publications must retain their own IDs while the live mailbox advances.
    int32_t *live, *snap;
    uint32_t* seq;
    float *weights, *live_weights;
    ck(cudaMalloc(&live, 8 * 4), "live ids");
    ck(cudaMalloc(&snap, 16 * 4), "snapshot ids");
    ck(cudaMalloc(&seq, 4), "seq");
    ck(cudaMalloc(&weights, 16 * 4), "weights");
    ck(cudaMalloc(&live_weights, 8 * 4), "live weights");
    const std::vector<int32_t> two_ids{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    ck(cudaMemcpy(d_ids, two_ids.data(), 16 * 4, cudaMemcpyHostToDevice), "two routes");
    ck(cudaMemset(weights, 0, 16 * 4), "weights");
    for (int mode = 0; mode < 3; ++mode) {
        ck(cudaMemset(seq, 0, 4), "reset seq");
        for (int step = 0; step < 2; ++step) {
            if (mode == 0) k::doorbell_publish(nullptr, d_ids + step * 8, weights, 0, 8, nullptr, live, live_weights, seq, nullptr, snap + step * 8);
            else if (mode == 1) k::doorbell_publish_res(nullptr, d_ids + step * 8, d_res, NE, 0, 8, nullptr, live, seq, nullptr, snap + step * 8);
            else k::doorbell_publish_value(nullptr, d_ids + step * 8, weights, 0, 8, nullptr, live, live_weights, seq, step + 1, nullptr, snap + step * 8);
        }
        std::vector<int32_t> got(16), last(8);
        uint32_t ring = 0;
        ck(cudaMemcpy(got.data(), snap, 16 * 4, cudaMemcpyDeviceToHost), "read snapshots");
        ck(cudaMemcpy(last.data(), live, 8 * 4, cudaMemcpyDeviceToHost), "read live ids");
        ck(cudaMemcpy(&ring, seq, 4, cudaMemcpyDeviceToHost), "read ring");
        ++cases;
        if (got != two_ids || !std::equal(last.begin(), last.end(), two_ids.begin() + 8) || ring != 2) ++bad;
    }
    cudaFree(live); cudaFree(snap); cudaFree(seq); cudaFree(weights); cudaFree(live_weights);
    std::printf("resident_plan: %d cases, %d failures\n", cases, bad);
    if (bad) return 1;
#if defined(STRATA_HIP_GFX906)
    if (!route_plan_parity(false)) return 1;
#if defined(STRATA_Q4_OPT)
    if (!route_plan_parity(true)) return 1;
#endif
#endif
    std::printf("resident_plan_parity OK\n");
    return 0;
}
