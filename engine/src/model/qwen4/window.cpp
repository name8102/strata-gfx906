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

void project(const core::WeightRef& weights, const void* activations, float* output, void* stream) {
    if (!weights.native_data) throw std::runtime_error("Window projection requires native GGUF blocks");
    native_mmvq(weights.native_type, weights.native_data, activations, output, weights.ne0, weights.ne1, 1, stream);
}

void read_hc(const LayerWeights& weights, const core::ModelGeometry& g, int half, WindowRow& x, void* stream) {
    const auto role = [half](Role r) { return hc_role(half, r); };
    FusedGrArgs a;
    a.R = x.residual;
    a.w_norm = data<float>(weights, role(Role::AttnNorm));
    a.w_down = data<uint16_t>(weights, role(Role::AttnDown));
    a.w_up = data<uint16_t>(weights, role(Role::AttnUp));
    a.w_inject = data<uint16_t>(weights, role(Role::AttnInject));
    a.eps = g.rms_eps;
    a.lo = x.low;
    a.rs = x.scales;
    a.inject_out = x.inject;
    a.mixed = x.mixed;
    fused_gr_read_multi(&a, 1, x.norm_scratch, stream);
    native_quantize_q8_1(x.mixed, x.activation, g.n_embd, 1, stream);
}

void write_hc(const core::ModelGeometry& g, const WindowRow& x, void* stream) {
    native_gr_post(x.residual, x.output, x.inject, x.residual, g.n_embd, g.hc, stream);
}

}  // namespace

void window_gdn(const LayerWeights& w, const core::ModelGeometry& g, float* recurrence, float* convolution,
                WindowRow& x, void* stream) {
    using namespace kernels;
    read_hc(w, g, 0, x, stream);
    project(get(w, Role::GdnQkv), x.activation, x.wide_a, stream);
    project(get(w, Role::GdnGate), x.activation, x.value_a, stream);
    gdn_conv_l2_multi(convolution, x.wide_a, data<float>(w, Role::GdnConv), x.wide_b,
                      g.ssm_conv_channels, 2 * g.ssm_k_heads, g.rms_eps, 1, stream, 0, true);
    gdn_ab_multi(x.mixed, data<uint16_t>(w, Role::GdnAlpha), data<uint16_t>(w, Role::GdnBeta),
                 data<float>(w, Role::GdnDt), data<float>(w, Role::GdnA), x.gate, x.beta, g.n_embd, g.ssm_v_heads, 1, stream);
    gdn_step_norm_multi(recurrence, x.wide_b, g.ssm_conv_channels, x.gate, x.beta, x.value_a,
                        data<float>(w, Role::GdnNorm), g.rms_eps, x.value_b, g.ssm_k_heads, g.ssm_v_heads, 1, x.keep, stream);
    native_quantize_q8_1(x.value_b, x.activation, g.ssm_value_dim, 1, stream);
    project(get(w, Role::GdnOutput), x.activation, x.output, stream);
    write_hc(g, x, stream);
}

void window_qsa(const LayerWeights& w, const core::ModelGeometry& g, int64_t context,
                const state::ResidentQsa& st, const kernels::RopeScaling& rope, WindowRow& x, void* stream) {
    using namespace kernels;
    const auto s = core::qsa_shapes(g);
    read_hc(w, g, 0, x, stream);
    auto* full_q = x.wide_a;
    auto* q = x.value_a;
    auto* k = x.wide_b;
    auto* v = x.wide_c;
    project(get(w, Role::QsaQ), x.activation, full_q, stream);
    project(get(w, Role::QsaK), x.activation, k, stream);
    project(get(w, Role::QsaV), x.activation, v, stream);
    const auto normalize = [&](const float* input, float* output, int rows, int width, int stride, Role role) {
        const auto* norm = data<float>(w, role);
        if (native_norm_rope_usable(width, s.n_rot)) {
            native_qsa_rms_norm_rope(input, stride, norm, output, rows, width, s.n_rot, g.rms_eps, rope, x.positions, stream);
        } else {
            if (input != output) copy_rows_strided(output, input, rows, width, stride, stream);
            native_qsa_rms_norm_weighted(output, norm, output, width, rows, g.rms_eps, stream);
            native_rope_apply(output, output, rows, width, s.n_rot, rope, x.positions, stream);
        }
    };
    normalize(k, k, s.n_head_kv, s.head_dim, s.head_dim, Role::QsaKNorm);
    kv_append_q8_step(st.k, st.v, st.k_scale, st.v_scale, st.page_table, x.steps, k, v, s, stream);
    bf16_gemv_fp32_mmvf(x.mixed, data<uint16_t>(w, Role::IdxK), x.index_k, g.n_embd, s.idx_dim, stream);
    const QsaIndexerBuffers ib{st.index_tail, st.index_dead, st.index_pooled, st.index_position};
    native_qsa_indexer_append(x.index_k, x.steps + kStepPos, 0, data<float>(w, Role::IdxKNorm), g.rms_eps,
                              ib, s, context, rope, stream);
    bf16_gemv_fp32_mmvf(x.mixed, data<uint16_t>(w, Role::IdxQ), x.index_q, g.n_embd, s.idx_n_head * s.idx_dim, stream);
    normalize(x.index_q, x.index_q, s.idx_n_head, s.idx_dim, s.idx_dim, Role::IdxQNorm);
    qsa_block_scores_long(st.index_pooled, st.index_dead, x.index_q, x.steps, 1, st.index_rows, s, x.scores, stream, 0);
    qsa_block_topk_long(x.scores, x.steps, 1, st.index_rows, x.selection_capacity, s, x.selected, stream, 0, nullptr);
    normalize(full_q, q, s.n_head, s.head_dim, 2 * s.head_dim, Role::QsaQNorm);
    qsa_decode_attn_batch(q, st.pools(), x.selected, x.steps, x.selection_capacity, s, x.attn_scratch, x.value_b, 1, stream);
    native_qsa_gate_apply(x.value_b, full_q, x.value_b, s.n_head, s.head_dim, stream);
    native_quantize_q8_1(x.value_b, x.activation, s.n_head * s.head_dim, 1, stream);
    project(get(w, Role::QsaOutput), x.activation, x.output, stream);
    write_hc(g, x, stream);
}

void window_moe(const LayerWeights& w, const core::ModelGeometry& g, const WindowExperts& experts,
                WindowRow& x, void* stream) {
    using namespace kernels;
    read_hc(w, g, 1, x, stream);
    const auto k = g.n_expert_used;
    bf16_gemv_fp32_mmvf(x.mixed, data<uint16_t>(w, Role::Router), x.scores, g.n_embd, g.n_expert, stream);
    route_and_plan_256x8(x.scores, x.ids, x.route_weights, 1, experts.slots, experts.cache_base, experts.slot_offsets,
                         0, x.plan, k, stream, nullptr, true);
    auto layout = native_expert_layout(experts.gu_type, experts.down_type, g.n_embd, g.n_ff);
    layout.decode_window = true;
    const auto ptr_off = (4 + k + 1 + 2 * k + 1) & ~1ll;
    const auto* starts = x.plan + 4;
    const auto* dst = starts + k + 1;
    const auto* src = dst + k;
    const auto* pointers = reinterpret_cast<const unsigned long long*>(x.plan + ptr_off);
    native_expert_grouped(layout, pointers, starts, x.plan, dst, src, k, k, x.activation, x.expert_scratch, x.parts, stream, 0);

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
    shared_expert_multi(1, x.mixed, nullptr, shared, data<uint16_t>(w, Role::SharedScale), x.wide_a, x.wide_b,
                        x.gate, x.shared, g.n_embd, g.n_ff, stream, x.activation);
    native_moe_combine(x.parts, x.route_weights, x.shared, x.output, g.n_embd, k, stream);
    write_hc(g, x, stream);
}

void window_ple(const kernels::PleWeights& w, const core::ModelGeometry& g,
                const float* embedding, float* history, WindowRow& x, void* stream) {
    using namespace kernels;
    if (w.key_bf16)
        bf16_gemv_fp32_mmvf(embedding, w.key_bf16, x.wide_a, g.n_embd, g.hc_dim(), stream);
    else {
        native_quantize_q8_1(embedding, x.activation, g.n_embd, 1, stream);
        native_mmvq(w.key_native_type, w.key_native_data, x.activation, x.wide_a, g.n_embd, g.hc_dim(), 1, stream);
    }
    bf16_gemv_fp32_mmvf(embedding, w.value_bf16, x.output, g.n_embd, g.n_embd, stream);
    NativePlePostopsBuffers buffers{x.wide_b, x.wide_c, x.gate, x.norm_scratch, x.wide_c, x.value_a, x.residual};
    native_ple_postops(x.wide_a, x.residual, x.output, history, w, buffers, stream);
    ple_history_advance(history, x.wide_c, stream);
}

}  // namespace strata::model::qwen4
