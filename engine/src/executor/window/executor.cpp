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
constexpr int64_t kLongSelectAt = 8192;  // gfx906 crossover used by the legacy Window.
constexpr int64_t ple_size = NG_HIST * NG_HC_DIM;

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
    uint64_t bytes;
};

Buffers bind(const core::ModelGeometry& g, int64_t capacity, int64_t slots, void* base = nullptr) {
    const auto s = core::qsa_shapes(g);
    const auto d = g.hc_dim(), n = g.n_embd, k = g.n_expert_used;
    const auto wide = std::max({d, g.ssm_conv_channels, 2 * s.n_head * s.head_dim, g.n_ff});
    const auto value = std::max({d, g.ssm_value_dim, s.n_head * s.head_dim});
    const auto max_score = std::max(g.n_expert, capacity / s.idx_block + 2);
    const auto select = qsa_selection_width(kTopkMaxCells, s);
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
                   i(8*T*k+16), i(qsa_topk_multi_scratch_ints(T)), f(T*k), f(T*qsa_decode_attn_scratch_floats(select, s)), select};
    const auto gc = T * g.n_gdn_layers() * g.ssm_conv_channels;
    const auto gh = T * g.n_gdn_layers() * g.ssm_v_heads;
    return {row, f(T*n), f(T*n), f(T*g.n_vocab), f(gc), f(gc), f(gh), f(gh), f(T*g.n_qsa_layers()*s.idx_dim),
            f((s.idx_block-1)*s.idx_dim), f(s.idx_dim), f(ple_size), f(T*ple_size), i(1), i(T), i(T), i(1),
            i(g.n_layers*g.n_expert), take.operator()<unsigned long long>(slots), i(T), i(capacity), used};
}

}  // namespace

struct WindowExecutor::Impl {
    const ModelView model;
    state::ResidentSequence& sequence;
    const core::ModelGeometry& g;
    hipStream_t stream;
    core::DeviceArena arena;
    Buffers b;
    const uint8_t* expert_base;
    std::vector<float> embedding, logits;
    std::vector<int32_t> q_positions, k_positions, index_positions;
    std::array<int32_t, T> tokens;
    // Rotary kernels capture either a null pointer (text) or the fixed
    // image-position table. Commit does not depend on the selection width tier.
    const bool graph, greedy;
    const TargetTaps taps;
    std::array<int32_t, T> picks;
    std::array<WindowGraph, 4> self_graphs;
    std::array<std::array<WindowGraph, T>, 4> verify_graphs;
    std::array<std::array<WindowGraph, T>, 2> commit_graphs;
    bool pending = false;
    int width = 0;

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
        if (graph && seq.streamed() && seq.capacity() >= kLongSelectAt) {
            timespec start{}, end{};
            if (timing) clock_gettime(CLOCK_MONOTONIC, &start);
            // Capture commands only. No synthetic position or uninitialized
            // KV is ever consumed during startup.
            const RotaryBinding text_positions(nullptr);
            width = 1;
            self_graphs[1].capture(stream, [&] { record(true, true); });
            for (width = 1; width <= T; ++width)
                verify_graphs[1][width - 1].capture(stream, [&] { record(false, true); });
            width = 0;
            if (timing) {
                clock_gettime(CLOCK_MONOTONIC, &end);
                const auto ms = (end.tv_sec - start.tv_sec) * 1000.0 + (end.tv_nsec - start.tv_nsec) / 1e6;
                std::fprintf(stderr, "Long Window capture: %d graphs in %.3f ms\n", T + 1, ms);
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

    WindowRows gdn_rows(const WindowRows& row, int64_t layer) const {
        auto x = row;
        x.wide_a = b.qkv + layer*T*g.ssm_conv_channels;
        x.wide_b = b.conv + layer*T*g.ssm_conv_channels;
        x.gate = b.gate + layer*T*g.ssm_v_heads;
        x.beta = b.beta + layer*T*g.ssm_v_heads;
        return x;
    }

    void record(bool self_commit, bool long_select) const {
        diagnostics::TraceOperators trace(model.trace_operators, graph ? "window-capture" : "window-eager");
        const auto s = core::qsa_shapes(g);
        auto row = b.row;
        row.width = width;
        model.embed.gather_dev(b.tokens, width, b.embedding, stream);
        prefill::gr_broadcast(b.embedding, row.residual, width, stream);
        int64_t gdn = 0, qsa = 0;
        for (int64_t layer = 0; layer < g.n_layers; ++layer) {
            trace.layer(layer);
            if (layer == 1) {
                auto* history = sequence.ple_history();
                if (!self_commit) {
                    copy(b.ple_work, history, ple_size*sizeof(float));
                    history = b.ple_work;
                }
                window_ple(model.ple_weights, g, b.ple, history, self_commit ? nullptr : b.ple_snapshots, row, stream);
            }
            const auto& w = *model.weights.qwen4_layer(layer);
            if (core::is_qsa_layer(g, layer)) {
                auto st = sequence.qsa(qsa);
                auto x = row;
                if (!self_commit) {
                    // Pooled blocks and KV are append-only. The step bounds
                    // keep unaccepted rows invisible; scratch holds mutable
                    // tail metadata until commit replays the accepted keys.
                    copy(b.index_tail, st.index_tail, (s.idx_block - 1)*s.idx_dim*sizeof(float));
                    copy(b.index_dead, st.index_dead, s.idx_dim*sizeof(float));
                    st.index_tail = b.index_tail;
                    st.index_dead = b.index_dead;
                    st.index_position = b.index_position;
                    x.index_k = b.index_keys + qsa*T*s.idx_dim;
                }
                window_qsa(w, g, sequence.capacity(), st, model.rope, x, long_select, stream);
                ++qsa;
            } else {
                auto x = self_commit ? row : gdn_rows(row, gdn);
                window_gdn(w, g, sequence.gdn(gdn), sequence.convolution(gdn), x, self_commit, stream);
                ++gdn;
            }
            taps.capture(layer, true, row.mixed, g.n_embd, 1, width, stream);
            window_router_scores(w, g, row, stream);
            const auto entries = width * g.n_expert_used;
            route_and_plan_256x8(row.scores, row.ids, row.route_weights, width, b.residency + layer*g.n_expert,
                                 expert_base, b.offsets, 0, row.plan, entries, stream, nullptr, true);
            auto weights = model.experts[layer].layout;
            weights.decode_window = true;
            // The resident branch of the device plan stores the count, bounds,
            // route destination and source token arrays before its blob pointers.
            const auto* starts = row.plan + 4;
            const auto* dst = starts + entries + 1;
            const auto* src = dst + entries;
            const auto ptr_off = (5 + 3 * entries + 1) & ~1ll;
            const auto* blobs = reinterpret_cast<const unsigned long long*>(row.plan + ptr_off);
            diagnostics::operator_dispatch("window route=resident-fused experts=%lld top_k=%lld entries=%lld plan=groups/starts/dst/src/blobs",
                                           (long long) g.n_expert, (long long) g.n_expert_used, (long long) entries);
            window_moe(w, g, weights, {blobs, starts, row.plan, dst, src, entries, entries}, row, stream);
            taps.capture(layer, false, row.residual, g.n_embd, g.hc, width, stream);
        }
        trace.layer(-1);
        window_head_mix(model.head_weights, g, row.residual, row.norm_scratch, row.low, row.scales, row.mixed, width, stream);
        if (width == 1) {
            std::string err;
            if (!model.head.run(row.mixed, b.logits, stream, err)) throw std::runtime_error(err);
        } else {
            ops::quantize_for_projection({row.mixed, width, g.n_embd, g.n_embd},
                                         ops::Q8Output::compact(row.activation, width, g.n_embd), stream);
            ops::project(ops::Q8Rows::compact(row.activation, width, g.n_embd),
                         model.head.projection_weights(),
                         {b.logits, width, g.n_vocab, g.n_vocab}, stream);
        }
        if (greedy) {
            SamplerParams sampler;
            sampler.greedy = true;
            sampler.temperature = 0;
            sample_tokens(b.logits, width, g.n_vocab, nullptr, 0, sampler, b.picks, stream);
        }
    }

    void record_commit() const {
        const auto s = core::qsa_shapes(g);
        QsaIndexerLayers il;
        int64_t qsa = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (!core::is_qsa_layer(g, l)) continue;
            const auto st = sequence.qsa(qsa);
            il.gamma[qsa] = window_index_norm(*model.weights.qwen4_layer(l));
            il.tail[qsa] = st.index_tail;
            il.dead[qsa] = st.index_dead;
            il.pooled[qsa] = st.index_pooled;
            il.block_pos[qsa++] = st.index_position;
        }
        native_qsa_indexer_append_steps_layers(b.index_keys, T*s.idx_dim, b.commit_positions, 1, width, 0,
                                               g.rms_eps, il, qsa, s, sequence.capacity(), model.rope, stream);
        auto row = b.row;
        row.width = width;
        const auto channels = g.ssm_conv_channels;
        const auto conv_off = g.ssm_state_size*g.ssm_state_size*g.ssm_v_heads;
        if (!gdn_commit_layers(sequence.gdn(0), conv_off + channels*(g.ssm_d_conv - 1), conv_off,
                               b.qkv, T*channels, b.conv, T*channels, b.gate, b.beta, T*g.ssm_v_heads,
                               channels, g.ssm_k_heads, g.ssm_v_heads, width, g.n_gdn_layers(), row.keep, stream)) {
            int64_t gdn = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                if (core::is_qsa_layer(g, l)) continue;
                auto x = gdn_rows(row, gdn);
                window_gdn_commit(*model.weights.qwen4_layer(l), g, sequence.gdn(gdn), sequence.convolution(gdn), x, stream);
                ++gdn;
            }
        }
        copy_indexed(sequence.ple_history(), b.ple_snapshots, ple_size, b.ple_keep, ple_size, stream);
    }

    void run(std::span<const int32_t> input, bool self_commit) {
        if (pending) throw std::logic_error("commit the pending Window first");
        const auto pos = sequence.committed();
        if ((self_commit && input.size() != 1) || input.empty() || input.size() > T || input.size() > static_cast<size_t>(sequence.capacity()-pos) ||
            std::any_of(input.begin(), input.end(), [&](int32_t token) { return token < 0 || token >= g.n_vocab; }))
            throw std::invalid_argument("invalid Window tokens or width");
        width = input.size();
        std::copy(input.begin(), input.end(), tokens.begin());
        const auto s = core::qsa_shapes(g);
        int32_t steps[T*kStepCount];
        uint32_t ngrams[T*PLE_N_HEADS];
        int32_t previous[2] = {sequence.ple_previous()[0], sequence.ple_previous()[1]};
        for (int t = 0; t < width; ++t) {
            qsa_step_fill(steps + t*kStepCount, pos+t, s);
            std::fill_n(q_positions.data() + t*s.n_head, s.n_head, pos+t);
            std::fill_n(k_positions.data() + t*s.n_head_kv, s.n_head_kv, pos+t);
            std::fill_n(index_positions.data() + t*s.idx_n_head, s.idx_n_head, pos+t);
            ngram_rows(tokens.data()+t, previous, 1, model.ple_constants, ngrams+t*PLE_N_HEADS);
            previous[0] = previous[1];
            previous[1] = tokens[t];
        }
        std::string err;
        if (!model.ple.gather_batch(ngrams, width, embedding.data(), err)) throw std::runtime_error(err);
        const int32_t keep = 1;
        try {
            upload(b.tokens, tokens.data(), width*sizeof(int32_t));
            upload(b.row.steps, steps, width*kStepCount*sizeof(int32_t));
            upload(b.row.q_positions, q_positions.data(), width*s.n_head*sizeof(int32_t));
            upload(b.row.k_positions, k_positions.data(), width*s.n_head_kv*sizeof(int32_t));
            upload(b.row.index_positions, index_positions.data(), width*s.idx_n_head*sizeof(int32_t));
            upload(b.ple, embedding.data(), width*g.n_embd*sizeof(float));
            if (self_commit) upload(b.row.keep, &keep, sizeof(keep));
            const bool long_select = !sequence.streamed() || pos + width >= kLongSelectAt;
            if (graph) {
                const auto variant = 2*(mrope_table() != nullptr) + long_select;
                auto& executable = self_commit ? self_graphs[variant] : verify_graphs[variant][width-1];
                executable.replay(stream, [&] { record(self_commit, long_select); });
            } else {
                record(self_commit, long_select);
            }
            if (greedy)
                check(hipMemcpyAsync(picks.data(), b.picks, width*sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                      "read Window picks");
            else
                check(hipMemcpyAsync(logits.data(), b.logits, width*g.n_vocab*sizeof(float), hipMemcpyDeviceToHost, stream),
                      "read Window logits");
            check(hipStreamSynchronize(stream), "finish Window");
        } catch (...) {
            (void) hipStreamSynchronize(stream);
            throw;
        }
        if (self_commit) sequence.publish(input);
        else pending = true;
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

std::span<const int32_t> WindowExecutor::pick(std::span<const int32_t> tokens, bool self_commit) {
    if (!impl_->greedy) throw std::logic_error("Window was not bound for greedy generation");
    impl_->run(tokens, self_commit);
    return {impl_->picks.data(), tokens.size()};
}

std::vector<float> WindowExecutor::read_logits(int row) {
    auto& m = *impl_;
    if (row < 0 || row >= m.width) throw std::logic_error("invalid Window logit row");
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
        const int32_t keep = accepted, ple_keep = accepted-1;
        int32_t positions[T];
        for (int t = 0; t < m.width; ++t) positions[t] = t < accepted ? sequence.committed()+t : -1;
        try {
            m.upload(m.b.row.keep, &keep, sizeof(keep));
            m.upload(m.b.ple_keep, &ple_keep, sizeof(ple_keep));
            m.upload(m.b.commit_positions, positions, m.width*sizeof(int32_t));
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
