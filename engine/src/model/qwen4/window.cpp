#include "strata/model/qwen4/window.hpp"

#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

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

void project(const core::WeightRef& weights, const void* activations, float* output, int width, void* stream) {
    if (!weights.native_data) throw std::runtime_error("Window projection requires native GGUF blocks");
    native_mmvq(weights.native_type, weights.native_data, activations, output, weights.ne0, weights.ne1, width, stream);
}

void read_hc(const LayerWeights& weights, const core::ModelGeometry& g, int half, WindowRows& x, void* stream) {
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
    fused_gr_read_multi(args.data(), x.width, x.norm_scratch, stream);
    native_quantize_q8_1(x.mixed, x.activation, g.n_embd, x.width, stream);
}

void write_hc(const core::ModelGeometry& g, const WindowRows& x, void* stream) {
    if (x.width == 1) native_gr_post(x.residual, x.output, x.inject, x.residual, g.n_embd, g.hc, stream);
    else native_gr_post_multi(x.residual, x.output, x.inject, x.residual, g.n_embd, g.hc, x.width, stream);
}

void bf16_project(const float* x, const uint16_t* w, float* y, int n_in, int n_out, int width, void* stream) {
    if (width == 1) bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream);
    else bf16_gemv_fp32_mmvf_multi(x, n_in, w, y, n_out, n_in, n_out, width, stream);
}

}  // namespace

void window_gdn(const LayerWeights& w, const core::ModelGeometry& g, float* recurrence, float* convolution,
                WindowRows& x, bool self_commit, void* stream) {
    using namespace kernels;
    read_hc(w, g, 0, x, stream);
    project(get(w, Role::GdnQkv), x.activation, x.wide_a, x.width, stream);
    project(get(w, Role::GdnGate), x.activation, x.value_a, x.width, stream);
    const auto* conv = data<float>(w, Role::GdnConv);
    const auto* alpha = data<uint16_t>(w, Role::GdnAlpha);
    const auto* beta = data<uint16_t>(w, Role::GdnBeta);
    const auto* dt = data<float>(w, Role::GdnDt);
    const auto* a = data<float>(w, Role::GdnA);
    if (x.width == 1) {
        gdn_conv_l2_multi(convolution, x.wide_a, conv, x.wide_b, g.ssm_conv_channels, 2 * g.ssm_k_heads,
                          g.rms_eps, 1, stream, 0, self_commit);
        gdn_ab_multi(x.mixed, alpha, beta, dt, a, x.gate, x.beta, g.n_embd, g.ssm_v_heads, 1, stream);
    } else {
        gdn_conv_ab_multi(convolution, x.wide_a, conv, x.wide_b, g.ssm_conv_channels, 2 * g.ssm_k_heads,
                          g.rms_eps, x.width, 0, self_commit, x.mixed, alpha, beta, dt, a, x.gate, x.beta,
                          g.n_embd, g.ssm_v_heads, stream);
    }
    gdn_step_norm_multi(recurrence, x.wide_b, g.ssm_conv_channels, x.gate, x.beta, x.value_a,
                        data<float>(w, Role::GdnNorm), g.rms_eps, x.value_b, g.ssm_k_heads, g.ssm_v_heads,
                        x.width, self_commit ? x.keep : nullptr, stream);
    native_quantize_q8_1(x.value_b, x.activation, g.ssm_value_dim, x.width, stream);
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

const float* window_index_norm(const LayerWeights& w) { return data<float>(w, Role::IdxKNorm); }

void window_qsa(const LayerWeights& w, const core::ModelGeometry& g, int64_t context,
                const state::ResidentQsa& st, const kernels::RopeScaling& rope, WindowRows& x,
                bool long_select, void* stream) {
    using namespace kernels;
    const auto s = core::qsa_shapes(g);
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
                                    window_index_norm(w), g.rms_eps, ib, s, context, rope, stream);
    bf16_project(x.mixed, data<uint16_t>(w, Role::IdxQ), x.index_q, g.n_embd, s.idx_n_head * s.idx_dim, x.width, stream);
    normalize(x.index_q, x.index_q, x.width * s.idx_n_head, s.idx_dim, s.idx_dim, x.index_positions, Role::IdxQNorm);
    // Keep the scorer's arithmetic fixed: a wide window can straddle the
    // crossover, but each row must select the same cells as a T=1 run.
    qsa_block_scores_long(st.index_pooled, st.index_dead, x.index_q, x.steps, x.width, st.index_rows, s, x.scores, stream, 0);
    if (long_select)
        qsa_block_topk_long(x.scores, x.steps, x.width, st.index_rows, x.selection_capacity, s, x.selected, stream, 0,
                           x.width == 1 && !st.host.present() ? nullptr : x.topk_scratch);
    else
        qsa_block_topk(x.scores, x.steps, x.width, st.index_rows, x.selection_capacity, s, x.selected, stream);
    normalize(full_q, q, x.width * s.n_head, s.head_dim, 2 * s.head_dim, x.q_positions, Role::QsaQNorm);
    const auto pools = st.pools();
    if (st.host.present())
        kv_stream_resolve(st.map, pools, st.host, kKvInt8, x.selected, x.steps, x.width, x.selection_capacity, s, stream);
    qsa_decode_attn_batch(q, pools, x.selected, x.steps, x.selection_capacity, s, x.attn_scratch, x.value_b, x.width, stream);
    native_qsa_gate_apply(x.value_b, full_q, x.value_b, x.width * s.n_head, s.head_dim, stream);
    native_quantize_q8_1(x.value_b, x.activation, s.n_head * s.head_dim, x.width, stream);
    project(get(w, Role::QsaOutput), x.activation, x.output, x.width, stream);
    write_hc(g, x, stream);
}

void window_moe(const LayerWeights& w, const core::ModelGeometry& g, const WindowExperts& experts,
                WindowRows& x, void* stream) {
    using namespace kernels;
    read_hc(w, g, 1, x, stream);
    const auto k = g.n_expert_used;
    const auto entries = x.width * k;
    bf16_project(x.mixed, data<uint16_t>(w, Role::Router), x.scores, g.n_embd, g.n_expert, x.width, stream);
    route_and_plan_256x8(x.scores, x.ids, x.route_weights, x.width, experts.slots, experts.cache_base, experts.slot_offsets,
                         0, x.plan, entries, stream, nullptr, true);
    auto layout = native_expert_layout(experts.gu_type, experts.down_type, g.n_embd, g.n_ff);
    layout.decode_window = true;
    const auto ptr_off = (4 + entries + 1 + 2 * entries + 1) & ~1ll;
    const auto* starts = x.plan + 4;
    const auto* dst = starts + entries + 1;
    const auto* src = dst + entries;
    const auto* pointers = reinterpret_cast<const unsigned long long*>(x.plan + ptr_off);
    native_expert_grouped(layout, pointers, starts, x.plan, dst, src, entries, entries, x.activation, x.expert_scratch, x.parts, stream, 0);

    const auto& gate = get(w, Role::SharedGate);
    const auto& up = get(w, Role::SharedUp);
    const auto& down = get(w, Role::SharedDown);
    NativeSharedWeights shared;
    shared.gate_type = gate.native_type;
    shared.up_type = up.native_type;
    shared.down_type = down.native_type;
    shared.gate_data = gate.native_data;
    shared.up_data = up.native_data;
    shared.down_data = down.native_data;
    shared.q8_1 = x.shared_activation;
    shared_expert_multi(x.width, x.mixed, nullptr, shared, data<uint16_t>(w, Role::SharedScale), x.wide_a, x.wide_b,
                        x.gate, x.shared, g.n_embd, g.n_ff, stream, x.activation);
    if (x.width == 1) native_moe_combine(x.parts, x.route_weights, x.shared, x.output, g.n_embd, k, stream);
    else native_moe_combine_multi(x.parts, x.route_weights, x.shared, x.output, g.n_embd, k, x.width, stream);
    write_hc(g, x, stream);
}

void window_ple(const kernels::PleWeights& w, const core::ModelGeometry& g,
                const float* embedding, float* history, float* snapshots, WindowRows& x, void* stream) {
    using namespace kernels;
    if (w.key_bf16)
        bf16_project(embedding, w.key_bf16, x.wide_a, g.n_embd, g.hc_dim(), x.width, stream);
    else {
        native_quantize_q8_1(embedding, x.activation, g.n_embd, x.width, stream);
        native_mmvq(w.key_native_type, w.key_native_data, x.activation, x.wide_a, g.n_embd, g.hc_dim(), x.width, stream);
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
