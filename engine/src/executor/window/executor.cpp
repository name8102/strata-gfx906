#include "strata/executor/window/executor.hpp"

#include "graph.hpp"

#include "strata/core/expert_cache.hpp"
#include "strata/diagnostics/operator_trace.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/ops/projection.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/model/qwen4/input.hpp"
#include "strata/model/qwen4/model_view.hpp"
#include "strata/model/qwen4/window.hpp"
#include "strata/prefill/kernels.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <list>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdexcept>
#include <vector>

namespace strata::executor {
namespace {
using namespace model::qwen4;
using namespace kernels;
constexpr int T = kWindowWidth;
// Bound launch grids without specializing graphs for every new index row.
constexpr std::array<int64_t, 2> select_bounds{8192, 32768};
constexpr size_t full_select = select_bounds.size();
constexpr size_t select_tiers = full_select + 1;
constexpr int64_t ple_size = NG_HIST * NG_HC_DIM;
std::atomic<uint64_t> next_binding{1};

void check(hipError_t status, const char* operation) {
    if (status != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

struct Buffers {
    WindowRows row;
    float *embedding, *ple, *logits;
    float *qkv, *conv, *gate, *beta, *index_keys;
    float *index_tail, *index_dead, *ple_work, *ple_snapshots;
    int32_t *index_position, *tokens, *commit_positions, *ple_keep, *residency;
    unsigned long long* offsets;
    int32_t *picks, *sample_history;
    VerifiedPrefix* verified;
    uint64_t bytes;
};

Buffers bind(const core::ModelGeometry& g, int64_t capacity, int64_t slots, void* base = nullptr,
             int rows = T, bool batch = false) {
    const int T = rows;
    const auto s = core::qsa_shapes(g);
    const auto d = g.hc_dim(), n = g.n_embd, k = g.n_expert_used;
    const auto wide = std::max({d, g.ssm_conv_channels, 2 * s.n_head * s.head_dim, g.n_ff});
    const auto value = std::max({d, g.ssm_value_dim, s.n_head * s.head_dim});
    const auto max_score = std::max(g.n_expert, capacity / s.idx_block + 2);
    const auto select = batch ? 0 : qsa_selection_width(kTopkMaxCells, s);
    const auto act_cols = std::max({n, g.ssm_value_dim, s.n_head * s.head_dim});
    uint64_t used = 0;
    const auto take = [&]<class U>(uint64_t elements) -> U* {
        auto* ptr = base ? reinterpret_cast<U*>(static_cast<uint8_t*>(base) + used) : nullptr;
        used = (used + elements * sizeof(U) + 255) & ~255ull;
        return ptr;
    };
    const auto f = [&](uint64_t size) { return take.operator()<float>(size); };
    const auto i = [&](uint64_t size) { return take.operator()<int32_t>(size); };
    const auto b = [&](uint64_t size) { return take.operator()<uint8_t>(size); };
    WindowRows row{f(T*d), f(T*n), f(T*d), f(T*g.hc_lr), f(T*g.hc), f(T*g.hc), f(T*n),
                   f(T*wide), f(T*wide), f(T*wide), f(T*value), f(T*value), f(T*g.ssm_v_heads), f(T*g.ssm_v_heads),
                   f(T*s.idx_dim), f(T*s.idx_n_head*s.idx_dim), f(T*max_score), f(T*n), f(T*k*n),
                   b(T*ops::activation_row_bytes(ops::ActivationFormat::q8_1, act_cols)),
                   b(T*ops::activation_row_bytes(ops::ActivationFormat::q8_1, n)), b(native_expert_scratch_bytes(T*k, g.n_ff)),
                   i(T*kStepCount), i(T*s.n_head), i(T*s.n_head_kv), i(T*s.idx_n_head), i(1), i(T*select), i(T*k),
                   i(8*T*k+16), i(batch ? 0 : qsa_topk_multi_scratch_ints(T)), f(T*k),
                   f(batch ? 0 : T*qsa_decode_attn_scratch_floats(select, s)), select};
    const auto gc = batch ? 0 : T * g.n_gdn_layers() * g.ssm_conv_channels;
    const auto gh = batch ? 0 : T * g.n_gdn_layers() * g.ssm_v_heads;
    return {row, f(T*n), f(T*n), f(T*g.n_vocab), f(gc), f(gc), f(gh), f(gh), f(T*g.n_qsa_layers()*s.idx_dim),
            f((s.idx_block-1)*s.idx_dim), f(s.idx_dim), f(ple_size), f(T*ple_size), i(1), i(T+1), i(T), i(1),
            i(g.n_layers*g.n_expert), take.operator()<unsigned long long>(slots), i(T), i(capacity + T - 1),
            take.operator()<VerifiedPrefix>(1), used};
}

}  // namespace

struct WindowExecutor::Impl {
    const ModelView model;
    const uint64_t binding = next_binding.fetch_add(1, std::memory_order_relaxed);
    state::ResidentSequence& sequence;
    const core::ModelGeometry& g;
    hipStream_t stream;
    core::DeviceArena arena;
    Buffers b;
    const uint8_t* expert_base;
    std::vector<float> embedding, logits;
    std::vector<int32_t> q_positions, k_positions, index_positions, staged_history;
    std::array<int32_t, T> staged_commit_positions;
    int32_t staged_keep = 0, staged_ple_keep = 0;
    std::array<int32_t, T+1> tokens;
    std::array<int32_t, T*kStepCount> steps;
    // Rotary kernels capture either a null pointer (text) or the fixed
    // image-position table. Commit does not depend on the selection width tier.
    const bool graph, greedy;
    const TargetTaps taps;
    std::array<WindowGraph, 2 * select_tiers> self_graphs;
    std::array<std::array<WindowGraph, T>, 2 * select_tiers> verify_graphs;
    std::array<std::array<WindowGraph, T>, 2 * select_tiers> prompt_graphs;
    std::array<std::array<bool, T>, 2 * select_tiers> eager_prompt{};
    std::array<std::array<WindowGraph, T>, 2> commit_graphs;
    std::array<std::array<WindowGraph, T>, 2> prefix_commit_graphs;
    struct FreePinned { void operator()(VerifiedPrefix* ptr) const { (void) hipHostFree(ptr); } };
    std::unique_ptr<VerifiedPrefix, FreePinned> host_verified;
    bool pending = false;
    int width = 0;
    int retained_logit_row = -1;

    struct Round {
        const SamplerParams* sampling;
        std::span<const int32_t> history;
        uint32_t stop_rows;
        VerifiedPrefix result{};
    };

    Impl(const ModelView& view, state::ResidentSequence& seq, core::ExpertCache& cache, void* compute, bool use_graph, bool use_greedy, TargetTaps target_taps, bool timing)
        : model(view), sequence(seq), g(view.geometry), stream(static_cast<hipStream_t>(compute)),
          arena(bind(g, seq.capacity(), cache.slots()).bytes), b(bind(g, seq.capacity(), cache.slots(), arena.base())),
          expert_base(cache.device_slot(0)),
          embedding(T*g.n_embd), logits(T*g.n_vocab), q_positions(T*g.n_head),
          k_positions(T*g.n_head_kv), index_positions(T*g.idx_q_heads), graph(use_graph), greedy(use_greedy), taps(target_taps) {
        if (g.n_expert != 256 || g.n_expert_used != 8 || !route_and_plan_256x8_supported())
            throw std::runtime_error("this Window requires the gfx906 256-by-8 resident Router");
        std::vector<int32_t> residency(g.n_layers * g.n_expert);
        for (int64_t layer = 0; layer < g.n_layers; ++layer)
            for (int64_t expert = 0; expert < g.n_expert; ++expert) {
                const auto slot = cache.slot_of(layer, expert);
                if (slot < 0) throw std::runtime_error("Window requires every expert slot to be resident");
                residency[layer * g.n_expert + expert] = slot;
            }
        std::vector<unsigned long long> offsets(cache.slots());
        for (int64_t i = 0; i < cache.slots(); ++i) offsets[i] = cache.slot_offset(i);
        check(hipMemcpy(b.residency, residency.data(), residency.size() * sizeof(int32_t), hipMemcpyHostToDevice),
              "bind resident Window plan");
        check(hipMemcpy(b.offsets, offsets.data(), offsets.size() * sizeof(unsigned long long), hipMemcpyHostToDevice),
              "bind expert slot offsets");
        if (greedy) {
            void* host;
            check(hipHostMalloc(&host, sizeof(VerifiedPrefix)), "allocate pinned Verify result");
            host_verified.reset(std::construct_at(static_cast<VerifiedPrefix*>(host)));
        }
        if (graph && seq.streamed()) {
            timespec start{}, end{};
            if (timing) clock_gettime(CLOCK_MONOTONIC, &start);
            // Capture commands only. No synthetic position or uninitialized
            // KV is ever consumed during startup.
            const RotaryBinding text_positions(nullptr);
            width = 1;
            const auto score_rows = seq.qsa(0).index_rows;
            self_graphs[full_select].capture(stream, [&] { record(true, score_rows); });
            try {
                for (width = 1; width <= T; ++width)
                    verify_graphs[full_select][width - 1].capture(stream, [&] { record(false, score_rows); });
            } catch (const WindowCaptureOutOfMemory& error) {
                std::fprintf(stderr, "Long Window pre-capture stopped at width %d: %s\n", width, error.what());
            }
            const int captured = width;
            width = 0;
            if (timing) {
                clock_gettime(CLOCK_MONOTONIC, &end);
                const auto ms = (end.tv_sec - start.tv_sec) * 1000.0 + (end.tv_nsec - start.tv_nsec) / 1e6;
                std::fprintf(stderr, "Long Window capture: %d graphs in %.3f ms\n", captured, ms);
            }
        }
    }

    ~Impl() { (void) hipStreamSynchronize(stream); }

    void upload(void* dst, const void* src, size_t bytes) const {
        check(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream), "upload Window input");
    }

    void copy(void* dst, const void* src, size_t bytes) const {
        check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream), "copy Window state");
    }

    WindowReplay replay() const {
        return {b.qkv, b.conv, b.gate, b.beta, b.index_keys, b.ple_snapshots, b.commit_positions, b.ple_keep};
    }

    void record_input(WindowRows& row) const {
        model.embed.gather_dev(b.tokens, row.width, b.embedding, stream);
        prefill::gr_broadcast(b.embedding, row.residual, row.width, stream);
    }

    void record_ple(WindowRows& row, bool self_commit) const {
        auto* history = sequence.ple_history();
        if (!self_commit) {
            copy(b.ple_work, history, ple_size*sizeof(float));
            history = b.ple_work;
        }
        window_ple(model.ple_weights, g, b.ple, history, self_commit ? nullptr : b.ple_snapshots, row, stream);
    }

    WindowGdnLane gdn_lane(const WindowRows& row, int64_t ordinal, bool self_commit) const {
        return {sequence.gdn(ordinal), sequence.convolution(ordinal), self_commit ? row.keep : nullptr, row.width};
    }

    void record_attention(WindowRows& row, int64_t layer, bool self_commit, int64_t score_rows) const {
        if (layer == 1) record_ple(row, self_commit);
        const auto& w = *model.weights.qwen4_layer(layer);
        const auto qsa = layer / g.qsa_interval;
        if (core::is_qsa_layer(g, layer)) {
            auto st = sequence.qsa(qsa);
            auto x = row;
            if (!self_commit) {
                // KV and pooled keys are append-only. Keep the mutable tail private
                // until commit replays accepted keys and publishes the new bounds.
                const auto s = core::qsa_shapes(g);
                copy(b.index_tail, st.index_tail, (s.idx_block - 1)*s.idx_dim*sizeof(float));
                copy(b.index_dead, st.index_dead, s.idx_dim*sizeof(float));
                st.index_tail = b.index_tail;
                st.index_dead = b.index_dead;
                st.index_position = b.index_position;
                x.index_k = b.index_keys + qsa*T*s.idx_dim;
            }
            window_qsa(w, g, sequence.capacity(), st, model.rope, x, score_rows, stream);
        } else {
            const auto gdn = layer - qsa;
            auto x = self_commit ? row : replay().gdn_rows(row, gdn, g);
            const auto lane = gdn_lane(row, gdn, self_commit);
            window_gdn(w, g, x, {&lane, 1}, stream);
        }
        taps.capture(layer, true, row.mixed, g.n_embd, 1, row.width, stream);
    }

    void record_experts(WindowRows& row, int64_t layer) const {
        const auto& w = *model.weights.qwen4_layer(layer);
        window_router_scores(w, g, row, stream);
        const auto entries = row.width * g.n_expert_used;
        const auto* residency = b.residency + layer*g.n_expert;
        if (row.width <= T) {
            route_and_plan_256x8(row.scores, row.ids, row.route_weights, row.width, residency,
                                 expert_base, b.offsets, 0, row.plan, entries, stream, nullptr, true);
        } else {
            native_router_topk_logits(row.scores, row.ids, row.route_weights, row.width, stream);
            resident_plan(row.ids, entries, g.n_expert_used, residency, g.n_expert, expert_base, b.offsets,
                          0, row.plan, entries, nullptr, 0, stream);
        }
        auto weights = model.experts[layer].layout;
        weights.decode_window = true;
        // The resident plan stores count, bounds, route destinations, source
        // tokens and aligned expert blob pointers.
        const auto* starts = row.plan + 4;
        const auto* dst = starts + entries + 1;
        const auto* src = dst + entries;
        const auto ptr_off = (5 + 3 * entries + 1) & ~1ll;
        const auto* blobs = reinterpret_cast<const unsigned long long*>(row.plan + ptr_off);
        diagnostics::operator_dispatch("window route=%s rows=%d experts=%lld top_k=%lld entries=%lld plan=groups/starts/dst/src/blobs",
                                       row.width <= T ? "resident-fused" : "topk+resident-plan", row.width,
                                       (long long) g.n_expert, (long long) g.n_expert_used, (long long) entries);
        window_moe(w, g, weights, {blobs, starts, row.plan, dst, src, entries, entries}, row, stream);
    }

    void record(bool self_commit, int64_t score_rows, bool predict = true) const {
        diagnostics::TraceOperators trace(model.trace_operators, graph ? "window-capture" : "window-eager");
        auto row = b.row;
        row.width = width;
        record_input(row);
        for (int64_t layer = 0; layer < g.n_layers; ++layer) {
            trace.layer(layer);
            record_attention(row, layer, self_commit, score_rows);
            record_experts(row, layer);
            taps.capture(layer, false, row.residual, g.n_embd, g.hc, width, stream);
        }
        if (!predict) return;
        trace.layer(-1);
        window_logits(model, row, {b.logits, width, g.n_vocab, g.n_vocab}, stream);
        if (greedy) {
            SamplerParams sampler;
            sampler.greedy = true;
            sampler.temperature = 0;
            sample_tokens(b.logits, width, g.n_vocab, nullptr, 0, sampler, b.picks, stream);
        }
    }

    void record_commit(bool verify = false) const { record_commit(verify, replay()); }

    void record_commit(bool verify, const WindowReplay& inputs) const {
        if (verify) {
            verify_prefix(b.tokens, b.picks, width, g.n_vocab, b.row.steps + kStepPos,
                          b.verified, b.row.keep, b.ple_keep, b.commit_positions, stream);
            check(hipGetLastError(), "select verified prefix");
        }
        auto row = b.row;
        row.width = width;
        window_commit(model, sequence, inputs, row, stream);
    }

    void stage_history(int h, std::span<const int32_t> history, std::span<const int32_t> input) {
        if (!h) return;
        // Row t starts at t and ends with input[t]. The sampler ignores the padding.
        const auto tail = history.last(std::min<size_t>(history.size(), h - 1));
        staged_history.reserve(h - 1 + input.size());
        staged_history.assign(h - 1 - tail.size(), -1);
        staged_history.insert(staged_history.end(), tail.begin(), tail.end());
        staged_history.insert(staged_history.end(), input.begin(), input.end());
        upload(b.sample_history, staged_history.data(), staged_history.size()*sizeof(int32_t));
    }

    struct Stage {
        int64_t score_rows;
        size_t tier;
        SamplerParams sampler;
    };

    void stage_commit(int accepted) {
        staged_keep = accepted;
        staged_ple_keep = accepted - 1;
        for (int t = 0; t < width; ++t)
            staged_commit_positions[t] = t < accepted ? sequence.committed() + t : -1;
        upload(b.row.keep, &staged_keep, sizeof(staged_keep));
        upload(b.ple_keep, &staged_ple_keep, sizeof(staged_ple_keep));
        upload(b.commit_positions, staged_commit_positions.data(), width*sizeof(int32_t));
    }

    Stage stage(std::span<const int32_t> input, bool self_commit, const Round* round) {
        if (pending) throw std::logic_error("commit the pending Window first");
        const auto pos = sequence.committed();
        if ((self_commit && input.size() != 1) || input.empty() || input.size() > T || input.size() > static_cast<size_t>(sequence.capacity()-pos) ||
            std::any_of(input.begin(), input.end(), [&](int32_t token) { return token < 0 || token >= g.n_vocab; }))
            throw std::invalid_argument("invalid Window tokens or width");
        width = input.size();
        retained_logit_row = -1;
        std::copy(input.begin(), input.end(), tokens.begin());
        const auto s = core::qsa_shapes(g);
        uint32_t ngrams[T*PLE_N_HEADS];
        int32_t previous[2] = {sequence.ple_previous()[0], sequence.ple_previous()[1]};
        for (int t = 0; t < width; ++t) {
            qsa_step_fill(steps.data() + t*kStepCount, pos+t, s);
            std::fill_n(q_positions.data() + t*s.n_head, s.n_head, pos+t);
            std::fill_n(k_positions.data() + t*s.n_head_kv, s.n_head_kv, pos+t);
            std::fill_n(index_positions.data() + t*s.idx_n_head, s.idx_n_head, pos+t);
            ngram_rows(tokens.data()+t, previous, 1, model.ple_constants, ngrams+t*PLE_N_HEADS);
            previous[0] = previous[1];
            previous[1] = tokens[t];
        }
        std::string err;
        if (!model.ple.gather_batch(ngrams, width, embedding.data(), err)) throw std::runtime_error(err);
        static constexpr int32_t keep = 1;
        SamplerParams sampler;
        sampler.greedy = !round || !round->sampling;
        const bool verify_prefix = round && !self_commit;
        if (verify_prefix) tokens[width] = round->stop_rows;
        upload(b.tokens, tokens.data(), (width + verify_prefix)*sizeof(int32_t));
        upload(b.row.steps, steps.data(), width*kStepCount*sizeof(int32_t));
        upload(b.row.q_positions, q_positions.data(), width*s.n_head*sizeof(int32_t));
        upload(b.row.k_positions, k_positions.data(), width*s.n_head_kv*sizeof(int32_t));
        upload(b.row.index_positions, index_positions.data(), width*s.idx_n_head*sizeof(int32_t));
        upload(b.ple, embedding.data(), width*g.n_embd*sizeof(float));
        if (self_commit) upload(b.row.keep, &keep, sizeof(keep));
        if (round && round->sampling) {
            sampler = *round->sampling;
            sampler.counter = pos;
            sampler.penalty_last_n = std::clamp<int64_t>(sampler.penalty_last_n, 0, round->history.size() + width);
            stage_history(sampler.penalty_last_n, round->history, input);
        }
        const auto needed = steps[(width - 1) * kStepCount + kStepNBid] + 1;
        const auto score_rows = sequence.qsa(0).index_rows;
        for (size_t i = 0; i < full_select; ++i) {
            if (needed <= select_bounds[i] && select_bounds[i] < score_rows)
                return {select_bounds[i], i, sampler};
        }
        return {score_rows, full_select, sampler};
    }

    void run(std::span<const int32_t> input, bool self_commit, Round* round = nullptr) {
        try {
            const auto [score_rows, tier, sampler] = stage(input, self_commit, round);
            const bool verify_prefix = round && !self_commit;
            auto& commit_graph = prefix_commit_graphs[mrope_table() != nullptr][width-1];
            if (graph) {
                const auto variant = select_tiers * (mrope_table() != nullptr) + tier;
                auto& executable = self_commit ? self_graphs[variant] : verify_graphs[variant][width-1];
                // Capture both graphs before launching either. Retrying a narrower Window is
                // safe after capture OOM, but not after an error that may have updated state.
                if (verify_prefix) commit_graph.capture(stream, [&] { record_commit(true); });
                executable.replay(stream, [&] { record(self_commit, score_rows); });
            } else {
                record(self_commit, score_rows);
            }
            if (round) {
                if (round->sampling) {
                    const int h = sampler.penalty_last_n;
                    sample_tokens(b.logits, width, g.n_vocab, h ? b.sample_history : nullptr, h, sampler, b.picks, stream, 1);
                }
                if (self_commit) {
                    check(hipMemcpyAsync(&host_verified->next, b.picks, sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                          "read Decode pick");
                } else {
                    if (graph) commit_graph.replay(stream, [&] { record_commit(true); });
                    else record_commit(true);
                    check(hipMemcpyAsync(host_verified.get(), b.verified, sizeof(VerifiedPrefix), hipMemcpyDeviceToHost, stream),
                          "read verified prefix");
                }
            } else {
                check(hipMemcpyAsync(logits.data(), b.logits, width*g.n_vocab*sizeof(float), hipMemcpyDeviceToHost, stream),
                      "read Window logits");
            }
            check(hipStreamSynchronize(stream), "finish Window");
        } catch (...) {
            (void) hipStreamSynchronize(stream);
            throw;
        }
        if (round) {
            round->result = {self_commit ? 1 : host_verified->kept, host_verified->next};
            if (round->result.kept < 1 || round->result.kept > width || round->result.next < 0 || round->result.next >= g.n_vocab)
                throw std::runtime_error("sampler did not return a valid prefix");
            sequence.publish(input.first(round->result.kept));
        } else if (self_commit) sequence.publish(input);
        else pending = true;
    }

    void append_known(std::span<const int32_t> input) {
        const bool self_commit = input.size() == 1;
        try {
            const auto staged = stage(input, self_commit, nullptr);
            if (!self_commit) stage_commit(width);
            const auto compute = [&] {
                record(self_commit, staged.score_rows, false);
                if (!self_commit) record_commit();
            };
            if (graph) {
                const auto variant = select_tiers * (mrope_table() != nullptr) + staged.tier;
                auto& executable = prompt_graphs[variant][width - 1];
                auto& eager = eager_prompt[variant][width - 1];
                if (!eager) {
                    try { executable.capture(stream, compute); }
                    catch (const WindowCaptureOutOfMemory&) { eager = true; }
                }
                if (eager) compute();
                else executable.replay(stream, compute);
            } else compute();
            check(hipStreamSynchronize(stream), "commit known prompt Window");
        } catch (...) {
            (void) hipStreamSynchronize(stream);
            throw;
        }
        sequence.publish(input);
    }

    std::span<const float> logit_view() const {
        return {logits.data(), static_cast<size_t>(width*g.n_vocab)};
    }
};

WindowExecutor::WindowExecutor(const ModelView& model, state::ResidentSequence& sequence,
                               core::ExpertCache& experts, void* compute, bool graph, bool greedy, TargetTaps taps, bool kv_timing)
    : impl_(std::make_unique<Impl>(model, sequence, experts, compute, graph, greedy, taps, kv_timing)) {}
WindowExecutor::~WindowExecutor() = default;

uint64_t WindowExecutor::workspace_bytes(const core::ModelGeometry& g, int64_t capacity, int64_t expert_slots) {
    return bind(g, capacity, expert_slots).bytes;
}

std::span<const float> WindowExecutor::append(int32_t token) {
    if (impl_->greedy) throw std::logic_error("greedy Window does not return logits");
    impl_->run(std::span(&token, 1), true);
    return impl_->logit_view();
}

std::span<const float> WindowExecutor::verify(std::span<const int32_t> tokens) {
    if (impl_->greedy) throw std::logic_error("greedy Window does not return logits");
    impl_->run(tokens, false);
    return impl_->logit_view();
}

void WindowExecutor::append_known(std::span<const int32_t> tokens) {
    impl_->append_known(tokens);
}

VerifiedPrefix WindowExecutor::verify_and_commit(std::span<const int32_t> tokens, const SamplerParams* sampling,
                                                  std::span<const int32_t> history, uint32_t stop_rows) {
    if (!impl_->greedy) throw std::logic_error("Window was not bound for generation");
    Impl::Round round{sampling, history, stop_rows};
    impl_->run(tokens, tokens.size() == 1, &round);
    return round.result;
}

struct WindowExecutor::BatchWorkspace::Impl {
    struct Lane {
        uint64_t binding = 0;
        int width = 0;
        int64_t score_rows = 0;
        const int32_t* rotary = nullptr;
        bool operator==(const Lane&) const = default;
    };
    struct Key {
        std::array<Lane, T> lanes{};
        bool predict = false;
        bool operator==(const Key&) const = default;
    };
    struct Entry {
        Key key;
        WindowGraph graph;
        bool eager = false;
    };
    explicit Impl(bool graphs) : graphs(graphs) {}
    const bool graphs;
    std::unique_ptr<core::DeviceArena> arena;
    Buffers buffers{};
    std::list<Entry> entries;

    const Buffers& bind_rows(const core::ModelGeometry& g) {
        if (!arena) {
            arena = std::make_unique<core::DeviceArena>(bind(g, 1, 0, nullptr, max_batch_rows, true).bytes);
            buffers = bind(g, 1, 0, arena->base(), max_batch_rows, true);
        }
        return buffers;
    }

    Entry& get(const Key& key) {
        const auto found = std::find_if(entries.begin(), entries.end(), [&](const Entry& entry) { return entry.key == key; });
        if (found != entries.end()) entries.splice(entries.begin(), entries, found);
        else {
            if (entries.size() == 8) entries.pop_back();
            entries.emplace_front();
            entries.front().key = key;
        }
        return entries.front();
    }
};

WindowExecutor::BatchWorkspace::BatchWorkspace(bool graphs) : impl_(std::make_unique<Impl>(graphs)) {}
WindowExecutor::BatchWorkspace::~BatchWorkspace() = default;
void WindowExecutor::BatchWorkspace::forget(const WindowExecutor& executor) {
    impl_->entries.remove_if([&](const Impl::Entry& entry) {
        return std::any_of(entry.key.lanes.begin(), entry.key.lanes.end(), [&](const Impl::Lane& lane) {
            return lane.binding == executor.impl_->binding;
        });
    });
}
void WindowExecutor::BatchWorkspace::clear() {
    impl_->entries.clear();
    impl_->arena.reset();
}

void WindowExecutor::batch_and_commit(std::span<BatchItem> items, BatchWorkspace& workspace) {
    if (items.empty() || items.size() > T) throw std::invalid_argument("invalid Window batch size");
    if (items.size() == 1) {
        auto& item = items.front();
        const RotaryBinding rotary(item.rotary_positions);
        if (item.prompt) {
            item.executor->append_known(item.tokens);
            item.result = {static_cast<int32_t>(item.tokens.size()), -1};
        } else {
            item.result = item.executor->verify_and_commit(item.tokens, item.sampling, item.history, item.stop_rows);
        }
        return;
    }
    auto& shared = *items.front().executor->impl_;
    const auto& g = shared.g;
    const auto& shared_rows = workspace.impl_->bind_rows(g);
    struct Lane {
        Impl* executor;
        WindowRows row;
        WindowReplay replay;
        Impl::Stage stage;
        int offset;
    };
    std::array<Lane, T> lanes;
    int total = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        auto& item = items[i];
        auto& m = *item.executor->impl_;
        if (!m.greedy || m.pending || &m.model.weights != &shared.model.weights || m.expert_base != shared.expert_base ||
            m.stream != shared.stream || item.tokens.empty() || item.tokens.size() > size_t(max_batch_rows-total) ||
            std::any_of(lanes.begin(), lanes.begin()+i, [&](const Lane& l) { return &l.executor->sequence == &m.sequence; }))
            throw std::invalid_argument("incompatible Window batch items");
        lanes[i].executor = &m;
        lanes[i].offset = total;
        total += item.tokens.size();
    }
    const bool predict = std::any_of(items.begin(), items.end(), [](const BatchItem& item) { return !item.prompt; });
    // The first executor already has T replay rows per GDN layer. Its bank
    // stays live through every lane's commit on this stream. Bind it by
    // offset instead of scattering the four replay tensors at every layer.
    const bool pack_gdn = total <= T;
    const auto bank = shared.replay();
    try {
        for (size_t i = 0; i < items.size(); ++i) {
            auto& item = items[i];
            auto& lane = lanes[i];
            auto& m = *lane.executor;
            const Impl::Round round{item.sampling, item.history, item.stop_rows};
            lane.stage = m.stage(item.tokens, item.tokens.size() == 1, item.prompt ? nullptr : &round);
            if (item.prompt && m.width > 1) m.stage_commit(m.width);
            lane.row = m.b.row;
            lane.row.residual = shared_rows.row.residual + lane.offset*g.hc_dim();
            lane.row.width = m.width;
            lane.replay = m.replay();
            if (pack_gdn) lane.replay.bind_gdn_slice(bank, lane.offset, m.width, g);
        }
        const auto compute = [&] {
            auto packed = shared_rows.row;
            packed.width = total;
            diagnostics::TraceOperators trace(shared.model.trace_operators, "window-batch");
            diagnostics::operator_dispatch("window batch requests=%zu rows=%d", items.size(), total);
            for (size_t i = 0; i < items.size(); ++i) lanes[i].executor->record_input(lanes[i].row);
            for (int64_t layer = 0; layer < g.n_layers; ++layer) {
                trace.layer(layer);
                if (pack_gdn && !core::is_qsa_layer(g, layer)) {
                    const auto ordinal = layer - layer/g.qsa_interval;
                    std::array<WindowGdnLane, T> states;
                    for (size_t i = 0; i < items.size(); ++i) {
                        auto& lane = lanes[i];
                        const bool self = lane.row.width == 1;
                        if (layer == 1) lane.executor->record_ple(lane.row, self);
                        states[i] = lane.executor->gdn_lane(lane.row, ordinal, self);
                    }
                    // Rebind a copy. MoE must not overwrite the replay bank.
                    auto rows = bank.gdn_rows(packed, ordinal, g);
                    window_gdn(*shared.model.weights.qwen4_layer(layer), g, rows, {states.data(), items.size()}, shared.stream);
                    for (size_t i = 0; i < items.size(); ++i) {
                        const auto& lane = lanes[i];
                        lane.executor->taps.capture(layer, true, rows.mixed + lane.offset*g.n_embd,
                                                    g.n_embd, 1, lane.row.width, shared.stream);
                    }
                } else {
                    for (size_t i = 0; i < items.size(); ++i) {
                        auto& lane = lanes[i];
                        const RotaryBinding rotary(items[i].rotary_positions);
                        lane.executor->record_attention(lane.row, layer, lane.row.width == 1, lane.stage.score_rows);
                    }
                }
                shared.record_experts(packed, layer);
                for (size_t i = 0; i < items.size(); ++i) {
                    auto& lane = lanes[i];
                    lane.executor->taps.capture(layer, false, lane.row.residual, g.n_embd, g.hc, lane.row.width, shared.stream);
                }
            }
            if (predict) {
                // Keep the prediction geometry unchanged for mixed Windows.
                trace.layer(-1);
                window_logits(shared.model, packed, {shared_rows.logits, total, g.n_vocab, g.n_vocab}, shared.stream);
            }
        };
        if (workspace.impl_->graphs) {
            BatchWorkspace::Impl::Key key{};
            key.predict = predict;
            for (size_t i = 0; i < items.size(); ++i)
                key.lanes[i] = {lanes[i].executor->binding, lanes[i].row.width, lanes[i].stage.score_rows, items[i].rotary_positions};
            auto& executable = workspace.impl_->get(key);
            if (!executable.eager) {
                try { executable.graph.capture(shared.stream, compute); }
                catch (const WindowCaptureOutOfMemory&) { executable.eager = true; }
            }
            if (executable.eager) compute();
            else executable.graph.replay(shared.stream, compute);
        } else compute();
        for (size_t i = 0; i < items.size(); ++i) {
            auto& lane = lanes[i];
            auto& m = *lane.executor;
            const auto width = lane.row.width;
            if (items[i].prompt) {
                if (width > 1) {
                    const RotaryBinding rotary(items[i].rotary_positions);
                    m.record_commit(false, lane.replay);
                }
                items[i].result = {width, -1};
                continue;
            }
            const auto* logits = shared_rows.logits + lane.offset*g.n_vocab;
            const int h = lane.stage.sampler.penalty_last_n;
            sample_tokens(logits, width, g.n_vocab, h ? m.b.sample_history : nullptr, h,
                          lane.stage.sampler, m.b.picks, m.stream, 1);
            if (width == 1) {
                m.copy(m.b.logits, logits, g.n_vocab*sizeof(float));
                check(hipMemcpyAsync(&m.host_verified->next, m.b.picks, sizeof(int32_t), hipMemcpyDeviceToHost, m.stream),
                      "read batch Decode pick");
            } else {
                const RotaryBinding rotary(items[i].rotary_positions);
                m.record_commit(true, lane.replay);
                copy_indexed(m.b.logits, logits, g.n_vocab, m.b.ple_keep, g.n_vocab, m.stream);
                check(hipMemcpyAsync(m.host_verified.get(), m.b.verified, sizeof(VerifiedPrefix), hipMemcpyDeviceToHost, m.stream),
                      "read batch verified prefix");
            }
        }
        check(hipStreamSynchronize(shared.stream), "finish Window batch");
    } catch (...) {
        (void) hipStreamSynchronize(shared.stream);
        throw;
    }
    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].prompt) continue;
        auto& m = *lanes[i].executor;
        const auto kept = m.width == 1 ? 1 : m.host_verified->kept;
        if (kept < 1 || kept > m.width || m.host_verified->next < 0 || m.host_verified->next >= g.n_vocab)
            throw std::runtime_error("sampler did not return a valid batch prefix");
        items[i].result = {kept, m.host_verified->next};
        m.retained_logit_row = kept-1;
    }
    for (size_t i = 0; i < items.size(); ++i)
        lanes[i].executor->sequence.publish(items[i].tokens.first(items[i].result.kept));
}

std::vector<float> WindowExecutor::read_logits(int row) {
    auto& m = *impl_;
    if (row < 0 || row >= m.width || (m.retained_logit_row >= 0 && row != m.retained_logit_row))
        throw std::logic_error("invalid Window logit row");
    if (m.retained_logit_row >= 0) row = 0;
    if (!m.greedy) {
        const auto logits = m.logit_view().subspan(row*m.g.n_vocab, m.g.n_vocab);
        return {logits.begin(), logits.end()};
    }
    std::vector<float> logits(m.g.n_vocab);
    check(hipMemcpy(logits.data(), m.b.logits + row*m.g.n_vocab, logits.size()*sizeof(float), hipMemcpyDeviceToHost),
          "read committed prediction");
    return logits;
}

int32_t WindowExecutor::sample(int row, SamplerParams params, std::span<const int32_t> history,
                               std::span<const float> saved) {
    auto& m = *impl_;
    if (saved.empty() ? (row < 0 || row >= m.width) : (row != 0 || saved.size() != size_t(m.g.n_vocab)))
        throw std::logic_error("invalid Window sample row");
    const size_t count = std::min<size_t>(params.penalty_last_n, history.size());
    params.penalty_last_n = count;
    auto* logits = m.b.logits + row*m.g.n_vocab;
    int32_t id = -1;
    try {
        if (!saved.empty()) m.upload(logits, saved.data(), saved.size_bytes());
        if (count) m.upload(m.b.sample_history, history.last(count).data(), count*sizeof(int32_t));
        sample_tokens(logits, 1, m.g.n_vocab, count ? m.b.sample_history : nullptr, count, params, m.b.picks, m.stream);
        check(hipMemcpyAsync(&id, m.b.picks, sizeof(id), hipMemcpyDeviceToHost, m.stream), "read sampled token");
        check(hipStreamSynchronize(m.stream), "finish sampling");
    } catch (...) {
        (void) hipStreamSynchronize(m.stream);
        throw;
    }
    if (id < 0 || id >= m.g.n_vocab) throw std::runtime_error("sampler did not return a valid token");
    return id;
}

bool WindowExecutor::pending() const { return impl_->pending; }

void WindowExecutor::commit(int accepted) {
    auto& m = *impl_;
    auto& sequence = m.sequence;
    if (!m.pending || accepted < 0 || accepted > m.width)
        throw std::logic_error("invalid Window commit");
    if (accepted) {
        try {
            m.stage_commit(accepted);
            if (m.graph) m.commit_graphs[mrope_table() != nullptr][m.width-1].replay(m.stream, [&] { m.record_commit(); });
            else m.record_commit();
            check(hipStreamSynchronize(m.stream), "commit Window prefix");
        } catch (...) {
            (void) hipStreamSynchronize(m.stream);
            throw;
        }
        sequence.publish(std::span(m.tokens.data(), accepted));
    }
    m.pending = false;
}

}  // namespace strata::executor
