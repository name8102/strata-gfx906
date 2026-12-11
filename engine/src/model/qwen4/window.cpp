#include "strata/model/qwen4/window.hpp"

#include "strata/core/weights.hpp"
#include "strata/core/native_head.hpp"
#include "strata/model/qwen4/model_view.hpp"
#include "strata/diagnostics/operator_trace.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/ops/projection.hpp"
#include "strata/quant/types.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace strata::model::qwen4 {
namespace {
using namespace kernels;

const core::WeightRef& get(const LayerWeights& weights, Role role) {
    const auto* w = weights.get(role);
    if (!w) throw std::runtime_error(std::string("missing Qwen4 window weight: ") + name(role));
    return *w;
}

template <class T> const T* data(const LayerWeights& weights, Role role) {
    return static_cast<const T*>(get(weights, role).data);
}

void project(const core::WeightRef& weights, const uint8_t* activations, float* output, int width, void* stream) {
    if (!weights.native_data) throw std::runtime_error("Window projection requires native GGUF blocks");
    ops::project(ops::Q8Rows::compact(activations, width, weights.ne0), weights.native_rows(),
                 {output, width, weights.ne1, weights.ne1}, stream);
}

void quantize(const float* input, uint8_t* output, int64_t columns, int width, void* stream) {
    ops::quantize_for_projection({input, width, columns, columns}, ops::Q8Output::compact(output, width, columns), stream);
}

void read_hc(const LayerWeights& weights, const core::ModelGeometry& g, int half, WindowRows& x, void* stream) {
    if (x.width > kWindowWidth) {
        // Keep the existing HC kernels and pack their outputs for the common projection.
        for (int first = 0; first < x.width; first += kWindowWidth) {
            auto slice = x;
            slice.width = std::min(kWindowWidth, x.width-first);
            slice.residual += first*g.hc_dim();
            slice.low += first*g.hc_lr;
            slice.scales += first*g.hc;
            slice.inject += first*g.hc;
            slice.mixed += first*g.n_embd;
            slice.activation += first*ops::activation_row_bytes(ops::ActivationFormat::q8_1, g.n_embd);
            read_hc(weights, g, half, slice, stream);
        }
        return;
    }
    const auto role = [half](Role r) { return hc_role(half, r); };
    std::array<FusedGrArgs, kWindowWidth> args;
    for (int t = 0; t < x.width; ++t) {
        auto& a = args[t];
        a.R = x.residual + t * g.hc_dim();
        a.w_norm = data<float>(weights, role(Role::AttnNorm));
        a.w_down = data<uint16_t>(weights, role(Role::AttnDown));
        a.w_up = data<uint16_t>(weights, role(Role::AttnUp));
        a.w_inject = data<uint16_t>(weights, role(Role::AttnInject));
        a.eps = g.rms_eps;
        a.lo = x.low + t * g.hc_lr;
        a.rs = x.scales + t * g.hc;
        a.inject_out = x.inject + t * g.hc;
        a.mixed = x.mixed + t * g.n_embd;
    }
#if defined(STRATA_WORKSTATION_WINDOW_HC)
    // Attention and MoE do not use wide_c until after the read on this stream.
    constexpr auto geometry = core::kCompiledGeometry;
    static_assert(kWindowWidth <= kFusedGrMaxT);
    static_assert(geometry.hc * (geometry.hc_lr + geometry.hc) <= geometry.hc_dim());
    diagnostics::operator_dispatch("hc half=%d rows=%d weights=bf16 accum=f32 read=k-split-fused-finish output=f32+q8_1",
                                   half, x.width);
    window_gr_read_split(args.data(), x.width, x.norm_scratch, x.wide_c, stream);
#else
    diagnostics::operator_dispatch("hc half=%d rows=%d residual=f32 pitch=%lld norm=f32 weights=bf16 lo=f32 mixed=f32 pitch=%lld accum=f32 read=checked-fused output=q8_1",
                                   half, x.width, (long long)g.hc_dim(), (long long)g.n_embd);
    fused_gr_read_multi(args.data(), x.width, x.norm_scratch, stream);
#endif
    quantize(x.mixed, x.activation, g.n_embd, x.width, stream);
}

void write_hc(const core::ModelGeometry& g, const WindowRows& x, void* stream) {
    if (x.width == 1) native_gr_post(x.residual, x.output, x.inject, x.residual, g.n_embd, g.hc, stream);
    else native_gr_post_multi(x.residual, x.output, x.inject, x.residual, g.n_embd, g.hc, x.width, stream);
}

void bf16_project(const float* x, const uint16_t* w, float* y, int n_in, int n_out, int width, void* stream) {
    ops::project({x, width, n_in, n_in}, {w, n_out, n_in, n_in}, {y, width, n_out, n_out}, stream);
}

}  // namespace

void window_logits(const ModelView& model, WindowRows& row, ops::F32Output logits, void* stream) {
    const auto& g = model.geometry;
    const auto width = row.width;
    if (logits.rows != width || logits.columns != g.n_vocab || logits.stride != g.n_vocab)
        throw std::invalid_argument("Window logits must use compact vocabulary rows");
    diagnostics::operator_dispatch("head rows=%d hc=checked-fused mixed=f32 projection=q8_1/native-gguf output=f32 pitch=%lld",
                                   width, (long long)g.n_vocab);
    window_head_mix(model.head_weights, g, row.residual, row.norm_scratch, row.low, row.scales, row.mixed, width, stream);
    if (width == 1) {
        std::string err;
        if (!model.head.run(row.mixed, logits.data, stream, err)) throw std::runtime_error(err);
    } else {
        ops::quantize_for_projection({row.mixed, width, g.n_embd, g.n_embd},
                                     ops::Q8Output::compact(row.activation, width, g.n_embd), stream);
        ops::project(ops::Q8Rows::compact(row.activation, width, g.n_embd), model.head.projection_weights(), logits, stream);
    }
}

void window_gdn(const LayerWeights& w, const core::ModelGeometry& g, WindowRows& x,
                std::span<const WindowGdnLane> lanes, void* stream) {
    using namespace kernels;
    int rows = 0;
    for (const auto& lane : lanes) {
        if (lane.width < 1 || lane.width > kWindowWidth - rows || (lane.keep && lane.width != 1))
            throw std::invalid_argument("invalid Window GDN lane");
        rows += lane.width;
    }
    if (!rows || rows != x.width) throw std::invalid_argument("Window GDN rows do not cover the projection");
    diagnostics::operator_dispatch("gdn rows=%d impl=small-window-recurrence qkv=f32 pitch=%lld state=f32 conv=f32 gate/beta=f32 accum=f32 commit=%s lanes=%zu",
                                   x.width, (long long)g.ssm_conv_channels,
                                   lanes.size() > 1 ? "per-lane" : lanes.front().keep ? "self" : "deferred", lanes.size());
    read_hc(w, g, 0, x, stream);
    project(get(w, Role::GdnQkv), x.activation, x.wide_a, x.width, stream);
    project(get(w, Role::GdnGate), x.activation, x.value_a, x.width, stream);
    const auto* conv = data<float>(w, Role::GdnConv);
    const auto* alpha = data<uint16_t>(w, Role::GdnAlpha);
    const auto* beta = data<uint16_t>(w, Role::GdnBeta);
    const auto* dt = data<float>(w, Role::GdnDt);
    const auto* a = data<float>(w, Role::GdnA);
    const auto* norm = data<float>(w, Role::GdnNorm);
    int first = 0;
    for (const auto& lane : lanes) {
        // Convolution time always starts at zero in this lane, even when
        // the corresponding projection starts in the middle of the pack.
        auto* qkv = x.wide_a + first*g.ssm_conv_channels;
        auto* h = x.wide_b + first*g.ssm_conv_channels;
        auto* mixed = x.mixed + first*g.n_embd;
        auto* gate = x.gate + first*g.ssm_v_heads;
        auto* b = x.beta + first*g.ssm_v_heads;
        if (lane.width == 1) {
            gdn_conv_l2_multi(lane.convolution, qkv, conv, h, g.ssm_conv_channels, 2 * g.ssm_k_heads,
                              g.rms_eps, 1, stream, 0, lane.keep != nullptr);
            gdn_ab_multi(mixed, alpha, beta, dt, a, gate, b, g.n_embd, g.ssm_v_heads, 1, stream);
        } else {
            gdn_conv_ab_multi(lane.convolution, qkv, conv, h, g.ssm_conv_channels, 2 * g.ssm_k_heads,
                              g.rms_eps, lane.width, 0, false, mixed, alpha, beta, dt, a, gate, b,
                              g.n_embd, g.ssm_v_heads, stream);
        }
        gdn_step_norm_multi(lane.recurrence, h, g.ssm_conv_channels, gate, b, x.value_a + first*g.ssm_value_dim,
                            norm, g.rms_eps, x.value_b + first*g.ssm_value_dim, g.ssm_k_heads, g.ssm_v_heads,
                            lane.width, lane.keep, stream);
        first += lane.width;
    }
    quantize(x.value_b, x.activation, g.ssm_value_dim, x.width, stream);
    project(get(w, Role::GdnOutput), x.activation, x.output, x.width, stream);
    write_hc(g, x, stream);
}

void window_gdn_commit(const LayerWeights& w, const core::ModelGeometry& g, float* recurrence,
                       float* convolution, WindowRows& x, void* stream) {
    gdn_conv_commit(convolution, x.wide_a, g.ssm_conv_channels, x.keep, stream);
    gdn_step_norm_multi(recurrence, x.wide_b, g.ssm_conv_channels, x.gate, x.beta, x.value_a,
                        data<float>(w, Role::GdnNorm), g.rms_eps, x.value_b, g.ssm_k_heads, g.ssm_v_heads,
                        x.width, x.keep, stream, x.width);
}

WindowRows WindowReplay::gdn_rows(WindowRows rows, int64_t layer, const core::ModelGeometry& g) const {
    rows.wide_a = qkv + layer*kWindowWidth*g.ssm_conv_channels;
    rows.wide_b = convolved + layer*kWindowWidth*g.ssm_conv_channels;
    rows.gate = gate + layer*kWindowWidth*g.ssm_v_heads;
    rows.beta = beta + layer*kWindowWidth*g.ssm_v_heads;
    return rows;
}

void WindowReplay::bind_gdn_slice(const WindowReplay& packed, int first, int count, const core::ModelGeometry& g) {
    if (first < 0 || count < 1 || count > kWindowWidth - first)
        throw std::invalid_argument("Window GDN replay slice exceeds the per-layer stride");
    qkv = packed.qkv + first*g.ssm_conv_channels;
    convolved = packed.convolved + first*g.ssm_conv_channels;
    gate = packed.gate + first*g.ssm_v_heads;
    beta = packed.beta + first*g.ssm_v_heads;
}

void window_commit(const ModelView& model, state::ResidentSequence& sequence,
                   const WindowReplay& replay, WindowRows row, void* stream) {
    using namespace kernels;
    diagnostics::TraceOperators trace(model.trace_operators, "window-commit-capture/eager");
    diagnostics::operator_dispatch("commit rows=%d accepted=device-keep gdn=state-only-recurrence index=accepted-raw-keys ple=post-accepted-row rejected-kv=invisible",
                                   row.width);
    const auto& g = model.geometry;
    const auto width = row.width;
    constexpr auto T = kWindowWidth;
    constexpr int64_t ple_size = NG_HIST * NG_HC_DIM;
    const auto s = core::qsa_shapes(g);
    QsaIndexerLayers il;
    int64_t qsa = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!core::is_qsa_layer(g, l)) continue;
        const auto st = sequence.qsa(qsa);
        il.gamma[qsa] = data<float>(*model.weights.qwen4_layer(l), Role::IdxKNorm);
        il.tail[qsa] = st.index_tail;
        il.dead[qsa] = st.index_dead;
        il.pooled[qsa] = st.index_pooled;
        il.block_pos[qsa++] = st.index_position;
    }
    native_qsa_indexer_append_steps_layers(replay.index_keys, T*s.idx_dim, replay.positions, 1, width, 0,
                                           g.rms_eps, il, qsa, s, sequence.capacity(), model.rope, stream);
    const auto channels = g.ssm_conv_channels;
    const auto conv_off = g.ssm_state_size*g.ssm_state_size*g.ssm_v_heads;
    if (!gdn_commit_layers(sequence.gdn(0), conv_off + channels*(g.ssm_d_conv - 1), conv_off,
                           replay.qkv, T*channels, replay.convolved, T*channels, replay.gate, replay.beta, T*g.ssm_v_heads,
                           channels, g.ssm_k_heads, g.ssm_v_heads, width, g.n_gdn_layers(), row.keep, stream)) {
        int64_t gdn = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (core::is_qsa_layer(g, l)) continue;
            auto x = replay.gdn_rows(row, gdn, g);
            window_gdn_commit(*model.weights.qwen4_layer(l), g, sequence.gdn(gdn), sequence.convolution(gdn), x, stream);
            ++gdn;
        }
    }
    kernels::copy_indexed(sequence.ple_history(), replay.ple_snapshots, ple_size, replay.ple_keep, ple_size, stream);
}



void window_qsa(const LayerWeights& w, const core::ModelGeometry& g, int64_t context,
                const state::ResidentQsa& st, const kernels::RopeScaling& rope, WindowRows& x,
                int64_t score_rows, void* stream) {
    using namespace kernels;
    const auto s = core::qsa_shapes(g);
    diagnostics::operator_dispatch("qsa rows=%d q/k/v=f32 index=f32 index-q-pitch=%lld scores=f32 pitch=%lld score=fdot2-f16/f32 tail=f32 attention=fdot2-int8/f16-scale/f32 visible=steps rope=f32-fast-math",
                                   x.width, (long long)(s.idx_n_head*s.idx_dim), (long long)score_rows);
    read_hc(w, g, 0, x, stream);
    auto* full_q = x.wide_a;
    auto* q = x.value_a;
    auto* k = x.wide_b;
    auto* v = x.wide_c;
    project(get(w, Role::QsaQ), x.activation, full_q, x.width, stream);
    project(get(w, Role::QsaK), x.activation, k, x.width, stream);
    project(get(w, Role::QsaV), x.activation, v, x.width, stream);
    const auto normalize = [&](const float* input, float* output, int rows, int width, int stride, const int32_t* positions, Role role) {
        const auto* norm = data<float>(w, role);
        if (native_norm_rope_usable(width, s.n_rot)) {
            native_qsa_rms_norm_rope(input, stride, norm, output, rows, width, s.n_rot, g.rms_eps, rope, positions, stream);
        } else {
            if (input != output) copy_rows_strided(output, input, rows, width, stride, stream);
            native_qsa_rms_norm_weighted(output, norm, output, width, rows, g.rms_eps, stream);
            native_rope_apply(output, output, rows, width, s.n_rot, rope, positions, stream);
        }
    };
    normalize(k, k, x.width * s.n_head_kv, s.head_dim, s.head_dim, x.k_positions, Role::QsaKNorm);
    if (x.width == 1)
        kv_append_q8_step(st.k, st.v, st.k_scale, st.v_scale, st.page_table, x.steps, k, v, s, stream, &st.host);
    else
        kv_append_q8_steps(st.k, st.v, st.k_scale, st.v_scale, st.page_table, x.steps, kStepCount, k, v,
                          s.n_head_kv * s.head_dim, x.width, s, stream, &st.host);
    bf16_project(x.mixed, data<uint16_t>(w, Role::IdxK), x.index_k, g.n_embd, s.idx_dim, x.width, stream);
    const QsaIndexerBuffers ib{st.index_tail, st.index_dead, st.index_pooled, st.index_position};
    native_qsa_indexer_append_steps(x.index_k, x.steps + kStepPos, kStepCount, x.width, 0,
                                    data<float>(w, Role::IdxKNorm), g.rms_eps, ib, s, context, rope, stream);
    bf16_project(x.mixed, data<uint16_t>(w, Role::IdxQ), x.index_q, g.n_embd, s.idx_n_head * s.idx_dim, x.width, stream);
    normalize(x.index_q, x.index_q, x.width * s.idx_n_head, s.idx_dim, s.idx_dim, x.index_positions, Role::IdxQNorm);
    // Keep the scorer's arithmetic fixed: a wide window can straddle the
    // crossover, but each row must select the same cells as a T=1 run.
    // The score matrix is per Window scratch, so its pitch can follow the
    // dispatch bound without changing the persistent indexer's row layout.
    qsa_block_scores_long(st.index_pooled, st.index_dead, x.index_q, x.steps, x.width, score_rows, s, x.scores, stream, 0);
    qsa_block_topk_long(x.scores, x.steps, x.width, score_rows, x.selection_capacity, s, x.selected, stream, 0,
                       x.width == 1 && !st.host.present() ? nullptr : x.topk_scratch);
    normalize(full_q, q, x.width * s.n_head, s.head_dim, 2 * s.head_dim, x.q_positions, Role::QsaQNorm);
    const auto pools = st.pools();
    if (st.host.present())
        kv_stream_resolve(st.map, pools, st.host, kKvInt8, x.selected, x.steps, x.width, x.selection_capacity, s, stream);
    qsa_decode_attn_batch(q, pools, x.selected, x.steps, x.selection_capacity, s, x.attn_scratch, x.value_b, x.width, stream);
    native_qsa_gate_apply(x.value_b, full_q, x.value_b, x.width * s.n_head, s.head_dim, stream);
    quantize(x.value_b, x.activation, s.n_head * s.head_dim, x.width, stream);
    project(get(w, Role::QsaOutput), x.activation, x.output, x.width, stream);
    write_hc(g, x, stream);
}

void window_router_scores(const LayerWeights& w, const core::ModelGeometry& g, WindowRows& x, void* stream) {
    read_hc(w, g, 1, x, stream);
    bf16_project(x.mixed, data<uint16_t>(w, Role::Router), x.scores, g.n_embd, g.n_expert, x.width, stream);
}

void window_moe(const LayerWeights& w, const core::ModelGeometry& g, const ops::ExpertWeights& layout,
                ops::ExpertBatch batch, WindowRows& x, void* stream) {
    const auto k = g.n_expert_used;
    const auto entries = x.width * k;
    ops::routed_experts(layout, batch, ops::Q8Rows::compact(x.activation, x.width, g.n_embd),
                        {x.expert_scratch, native_expert_scratch_bytes(entries, g.n_ff)},
                        {x.parts, entries, g.n_embd, g.n_embd}, stream);

    const auto& gate = get(w, Role::SharedGate);
    const auto& up = get(w, Role::SharedUp);
    const auto& down = get(w, Role::SharedDown);
    const auto n = g.n_embd;
    const ops::F32Output shared_output{x.shared, x.width, n, n};
    ops::project_shared_expert({x.mixed, x.width, n, n}, ops::Q8Rows::compact(x.activation, x.width, n),
                              {gate.native_rows(), up.native_rows(), down.native_rows(),
                               {data<uint16_t>(w, Role::SharedScale), 1, n, n}},
                              {{x.wide_a, x.width, g.n_ff, g.n_ff}, {x.wide_b, x.width, g.n_ff, g.n_ff},
                               {x.gate, x.width, 1, 1}, ops::Q8Output::compact(x.shared_activation, x.width, g.n_ff)},
                              shared_output, stream);
    const ops::F32Rows routed{x.parts, entries, n, n}, weights{x.route_weights, x.width, k, k}, shared{x.shared, x.width, n, n};
#if defined(STRATA_HIP_GFX906)
    const ops::HcWrite hc{{x.residual, x.width, g.hc_dim(), g.hc_dim()}, {x.inject, x.width, g.hc, g.hc}};
    if (ops::try_combine_experts_hc(routed, weights, shared, x.gate, hc, stream)) return;
#endif
    ops::apply_shared_expert_gate(shared_output, x.gate, stream);
    ops::combine_experts(routed, weights, shared, {x.output, x.width, n, n}, stream);
    write_hc(g, x, stream);
}

void window_ple(const kernels::PleWeights& w, const core::ModelGeometry& g,
                const float* embedding, float* history, float* snapshots, WindowRows& x, void* stream) {
    using namespace kernels;
    diagnostics::operator_dispatch("ple rows=%d embedding=f32 key=%s value=bf16 projection=f32 history=f32 order=oldest-to-newest commit=%s",
                                   x.width, w.key_bf16 ? "bf16" : "native-gguf/q8_1",
                                   snapshots ? "post-row-snapshots" : "self");
    if (w.key_bf16)
        bf16_project(embedding, w.key_bf16, x.wide_a, g.n_embd, g.hc_dim(), x.width, stream);
    else {
        quantize(embedding, x.activation, g.n_embd, x.width, stream);
        ops::project(ops::Q8Rows::compact(x.activation, x.width, g.n_embd),
                     {w.key_native_data, w.key_native_type, g.hc_dim(), g.n_embd, quant::row_bytes(w.key_native_type, g.n_embd)},
                     {x.wide_a, x.width, g.hc_dim(), g.hc_dim()}, stream);
    }
    bf16_project(embedding, w.value_bf16, x.output, g.n_embd, g.n_embd, x.width, stream);
    if (snapshots) {
        native_ple_postops_batch_snap(x.wide_a, x.residual, x.output, history, w, x.wide_b, x.wide_c, x.gate,
                                     x.width, snapshots, stream);
        return;
    }
    NativePlePostopsBuffers buffers{x.wide_b, x.wide_c, x.gate, x.norm_scratch, x.wide_c, x.value_a, x.residual};
    native_ple_postops(x.wide_a, x.residual, x.output, history, w, buffers, stream);
    ple_history_advance(history, x.wide_c, stream);
}

}  // namespace strata::model::qwen4
