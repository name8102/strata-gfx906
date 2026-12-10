#include "strata/model/qwen4/chunk_attention.hpp"

#include "strata/core/weights.hpp"
#include "strata/diagnostics/operator_trace.hpp"
#include "strata/diagnostics/tensor_fixture.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/ops/projection.hpp"
#include "strata/ops/moe.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/state/resident_sequence.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <vector>
#include <string>
#include <string_view>
#include <utility>

namespace strata::model::qwen4 {
namespace {

const core::WeightRef& weight(const LayerWeights& layer, Role role) {
    const auto* w = layer.get(role);
    if (!w) throw std::runtime_error(std::string("missing Qwen4 weight: ") + name(role));
    return *w;
}

const uint16_t* bf16(const LayerWeights& layer, Role role) {
    const auto& w = weight(layer, role);
    if (!w.data || w.kind != core::WeightKind::Bf16InF32)
        throw std::runtime_error(std::string("expected a resident BF16 weight: ") + name(role));
    return static_cast<const uint16_t*>(w.data);
}

const float* f32(const LayerWeights& layer, Role role) {
    const auto& w = weight(layer, role);
    if (!w.data || w.kind != core::WeightKind::F32)
        throw std::runtime_error(std::string("expected a resident FP32 weight: ") + name(role));
    return static_cast<const float*>(w.data);
}

void native_projection(const core::WeightRef& w, const uint16_t* input, float* output, int64_t rows,
                       bool half_output, int64_t half_pitch, ops::Projection& gemm) {
    if (!w.native_data) throw std::runtime_error("expected resident GGUF blocks for a projection");
    const auto weight = w.native_rows();
    const ops::F16Rows x{input, rows, w.ne0, w.ne0};
    if (half_output)
        gemm.project(x, weight, ops::F16Output{reinterpret_cast<uint16_t*>(output), rows, w.ne1, half_pitch});
    else
        gemm.project(x, weight, ops::F32Output{output, rows, w.ne1, w.ne1});
}

const uint16_t* hc_read(const LayerWeights& weights, const core::ModelGeometry& g, int64_t rows,
                        int half, ChunkAttention& x, ops::Projection& gemm,
                        const diagnostics::TensorFixture* fixture = nullptr) {
    using namespace prefill;
    const auto role = [half](Role r) { return hc_role(half, r); };
    auto* stream = gemm.stream();
    const float eps = static_cast<float>(g.rms_eps);
    const auto d = g.hc_dim(), n = g.n_embd;
    const auto* norm = f32(weights, role(Role::AttnNorm));
    const auto* down = bf16(weights, role(Role::AttnDown));
    const auto* up = bf16(weights, role(Role::AttnUp));
    const auto* inject = bf16(weights, role(Role::AttnInject));
    const bool raw = gemm.f16_raw_capable() && rows > 64;
    const bool hc_half = gemm.hc_fp16_enabled() && rows >= 64;
    const bool xn_half = hc_half || gemm.bf16_converts_x();
    const bool mixed_half = gemm.f16_raw_capable();
    const bool norm_ready = half == 1 && std::exchange(x.moe_norm_ready, false);
    if (!norm_ready) gr_norm_rs(x.residual, norm, eps, x.row_scale, x.normalized, rows, stream, nullptr, d, xn_half);
    gemm.bf16(x.normalized, down, x.down, rows, g.hc_lr, d, 0, 0, 0, xn_half);
    gr_silu(x.down, x.activated, rows, stream);
    const bool half_up = hc_half && gemm.hc_up_fp16_out(x.activated, up, reinterpret_cast<uint16_t*>(x.up),
                                                      rows, d, g.hc_lr, 2 * d);
    if (!half_up) gemm.bf16(x.activated, up, x.up, rows, d, g.hc_lr);
    static_assert(core::kCompiledGeometry.hc == 4);
    gemm.hc_inject(x.normalized, inject, x.inject, rows, d, xn_half);
    auto* mixed_bf16 = raw && mixed_half && n % 256 == 0 ? nullptr : x.mixed_bf16;
    if (half_up)
        gr_mix_r_fp16(x.residual, x.row_scale, norm, reinterpret_cast<uint16_t*>(x.up), 2 * d, x.mixed,
                      mixed_bf16, rows, stream, x.mixed_half);
    else
        gr_mix_r(x.residual, x.row_scale, norm, x.up, x.mixed, mixed_bf16, rows, stream, x.mixed_half);

    diagnostics::operator_dispatch("hc half=%d rows=%lld residual=f32 pitch=%lld norm=%s up=%s up-pitch=%lld mixed=%s pitch=%lld accum=projection-policy inject=dot2-f32-f16-round norm-source=%s",
                                   half, (long long)rows, (long long)d, xn_half ? "f16" : "f32",
                                   half_up ? "f16" : "f32", (long long)(half_up ? 2*d : d),
                                   mixed_half ? "f16" : "bf16", (long long)n, norm_ready ? "attention-write" : "separate");
    if (fixture) {
        const auto count = std::min<int64_t>(16, rows), first = rows - count, r = g.hc_lr;
        fixture->dump("hc-residual-in.f32", x.residual + first*d, count, d, d);
        fixture->dump("hc-scale.f32", x.row_scale + first*g.hc, count, g.hc, g.hc);
        fixture->dump(xn_half ? "hc-normalized.f16" : "hc-normalized.bf16", x.normalized + first*d, count, d, d);
        fixture->dump("hc-down.f32", x.down + first*r, count, r, r);
        fixture->dump("hc-silu.bf16", x.activated + first*r, count, r, r);
        fixture->dump("hc-inject.f32", x.inject + first*g.hc, count, g.hc, g.hc);
        if (half_up) fixture->dump("hc-up.f16", reinterpret_cast<const uint16_t*>(x.up) + first*2*d, count, d, 2*d);
        else fixture->dump("hc-up.f32", x.up + first*d, count, d, d);
    }
    return gemm.f16_raw_capable() ? x.mixed_half : mixed_bf16;
}

void finish_attention([[maybe_unused]] const LayerWeights& weights, const core::ModelGeometry& g, int64_t rows,
                      ChunkAttention& x, ops::Projection& gemm, bool out_half, [[maybe_unused]] bool prepare_moe_norm) {
    using namespace prefill;
    auto* stream = gemm.stream();
    x.moe_norm_ready = false;
    const auto* output = reinterpret_cast<const uint16_t*>(x.output);
#if defined(STRATA_HIP_GFX906)
    if (prepare_moe_norm && rows > 64 && out_half && gemm.hc_fp16_enabled()) {
        // The producer writes 2*N half elements per row. The following MoE
        // read uses the resulting image on the same stream, in the same buffers.
        const auto* next_norm = f32(weights, hc_role(1, Role::AttnNorm));
        gr_write_norm_rs_f16bo(x.residual, output, x.inject, g.hc, next_norm, static_cast<float>(g.rms_eps),
                               x.row_scale, x.normalized, rows, stream, nullptr, g.hc_dim(), true);
        x.moe_norm_ready = true;
        return;
    }
#endif
    if (out_half) {
        gr_write_f16bo(x.residual, output, x.inject, g.hc, rows, stream);
    } else {
        gr_write(x.residual, x.output, x.inject, g.hc, rows, stream);
    }
}

struct QsaFixture : diagnostics::TensorFixture {
    using TensorFixture::TensorFixture;

    void pools(const kernels::QsaAttnPools& pools, const kernels::QsaShapes& s, int64_t rows) const {
        const auto pages = (rows + s.page_size - 1) / s.page_size;
        std::vector<int32_t> table(pages);
        check(hipMemcpyAsync(table.data(), pools.page_table, table.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        const auto lo = *std::min_element(table.begin(), table.end());
        const auto hi = *std::max_element(table.begin(), table.end());
        // The diagnostic is limited to a cold chunk. Reject unexpected page
        // mappings instead of copying unbounded or uninitialized device memory.
        auto ordered = table;
        std::sort(ordered.begin(), ordered.end());
        if (lo != 0 || hi != pages - 1 || std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end())
            throw std::runtime_error("QSA fixture expects the cold chunk to occupy the first physical pages");
        write("pages.i32", table);
        const auto physical_rows = pages * s.n_head_kv * s.page_size;
        dump("k.i8", pools.k_q, physical_rows, s.head_dim, s.head_dim);
        dump("v.i8", pools.v_q, physical_rows, s.head_dim, s.head_dim);
        const auto scales = s.head_dim / 64;
        dump("k-scale.f16", pools.k_scale, physical_rows, scales, scales);
        dump("v-scale.f16", pools.v_scale, physical_rows, scales, scales);
    }
};

}  // namespace

void gdn_attention_half(const LayerWeights& weights, const core::ModelGeometry& g, int64_t rows,
                        float* recurrence, float* convolution, ChunkAttention& x, ops::Projection& gemm,
                        bool prepare_moe_norm) {
    using namespace prefill;
    auto* stream = gemm.stream();
    const float eps = static_cast<float>(g.rms_eps);
    const auto n = g.n_embd, hv = g.ssm_v_heads;
    const auto* alpha = bf16(weights, Role::GdnAlpha);
    const auto* beta = bf16(weights, Role::GdnBeta);
    const auto* dt = f32(weights, Role::GdnDt);
    const auto* decay = f32(weights, Role::GdnA);
    const auto* conv = f32(weights, Role::GdnConv);
    const auto* gdn_norm = f32(weights, Role::GdnNorm);
    const auto& qkv = weight(weights, Role::GdnQkv);
    const auto& z = weight(weights, Role::GdnGate);
    const auto& out = weight(weights, Role::GdnOutput);
    const bool mixed_half = gemm.f16_raw_capable();
    const bool raw = mixed_half && rows > 64;
    const auto* mixed = hc_read(weights, g, rows, 0, x, gemm);
    // Keep the half convolution's compact layout. Only its QKV accumulation changes.
    if (raw) {
        if (!qkv.native_data) throw std::runtime_error("expected resident GGUF blocks for GDN QKV");
        gemm.project({x.mixed_half, rows, qkv.ne0, qkv.ne0}, qkv.native_rows(),
                     ops::F16Output{reinterpret_cast<uint16_t*>(x.qkv), rows, qkv.ne1, qkv.ne1}, ops::Accumulator::f32);
    } else {
        native_projection(qkv, x.mixed_half, x.qkv, rows, false, 0, gemm);
    }
    const bool z_half = raw && z.ne0 * z.ne1 <= gemm.scratch_elems();
    native_projection(z, x.mixed_half, x.z, rows, z_half, 2 * z.ne1, gemm);
    const bool ab_half = raw && mixed_half && gemm.bf16_pair_f16_out(x.mixed_half, alpha, beta,
                                                                  reinterpret_cast<uint16_t*>(x.ab), rows, hv, n);
    if (ab_half) {
        gdn_gates_f16(reinterpret_cast<const uint16_t*>(x.ab), dt, decay, x.gate, x.beta, rows, stream);
    } else {
        gemm.bf16(mixed, alpha, x.ab, rows, hv, n, 2 * hv, 0, 0, mixed_half);
        gemm.bf16(mixed, beta, x.ab + hv, rows, hv, n, 2 * hv, 0, 0, mixed_half);
        gdn_gates(x.ab, dt, decay, x.gate, x.beta, rows, stream);
    }
    if (raw)
        gdn_conv_f16(convolution, reinterpret_cast<const uint16_t*>(x.qkv), conv, x.convolved, rows, eps, stream);
    else
        gdn_conv(convolution, x.qkv, conv, x.convolved, rows, eps, stream);
    if (z_half)
        gdn_recurrence_f16z(recurrence, x.convolved, x.gate, x.beta, reinterpret_cast<const uint16_t*>(x.z), gdn_norm,
                           eps, x.normalized_gdn, x.normalized_gdn_half, rows, stream, 0);
    else
        gdn_recurrence(recurrence, x.convolved, x.gate, x.beta, x.z, gdn_norm,
                       eps, x.normalized_gdn, x.normalized_gdn_half, rows, stream);
    const bool out_half = raw && out.ne0 * out.ne1 <= gemm.scratch_elems();
    native_projection(out, x.normalized_gdn_half, x.output, rows, out_half, 2 * out.ne1, gemm);
    finish_attention(weights, g, rows, x, gemm, out_half, prepare_moe_norm);
}

void qsa_attention_half(const LayerWeights& weights, const core::ModelGeometry& g, int64_t pos,
                        int64_t rows, int64_t capacity, const state::ResidentQsa& state,
                        const kernels::RopeScaling& rope, ChunkAttention& x, ChunkQsa& qsa, ops::Projection& gemm,
                        const kernels::QsaAttnPools* stage, std::string_view fixture_path, bool prepare_moe_norm) {
    using namespace prefill;
    using namespace kernels;
    const auto s = core::qsa_shapes(g);
    const auto kv_cols = s.n_head_kv * s.head_dim, q_cols = s.n_head * s.head_dim;
    const auto index_cols = s.idx_n_head * s.idx_dim;
    const auto* index_k = bf16(weights, Role::IdxK);
    const auto* index_q = bf16(weights, Role::IdxQ);
    const auto* key_norm = f32(weights, Role::QsaKNorm);
    const auto* query_norm = f32(weights, Role::QsaQNorm);
    const auto* index_k_norm = f32(weights, Role::IdxKNorm);
    const auto* index_q_norm = f32(weights, Role::IdxQNorm);
    const auto& wk = weight(weights, Role::QsaK);
    const auto& wv = weight(weights, Role::QsaV);
    const auto& wq = weight(weights, Role::QsaQ);
    const auto& wo = weight(weights, Role::QsaOutput);
    const float eps = static_cast<float>(g.rms_eps);
    auto* stream = gemm.stream();
    const auto* mixed = hc_read(weights, g, rows, 0, x, gemm);
    const bool half_input = gemm.f16_raw_capable(), raw = half_input && rows > 64;
    const auto half_output = [&](const core::WeightRef& w) { return raw && w.ne0 * w.ne1 <= gemm.scratch_elems(); };
    const bool k_half = half_output(wk), v_half = half_output(wv), q_half = half_output(wq);

    // GDN and QSA are mutually exclusive. Reuse the projection and value rows
    // of the active chunk; before Q normalization q stores the projected K halves.
    auto* q_full = x.qkv;
    auto* q = x.z;
    auto* k = x.convolved;
    auto* v = k + rows * kv_cols;
    auto* attn = x.normalized_gdn;
    native_projection(wk, x.mixed_half, k_half ? q : k, rows, k_half, 2 * kv_cols, gemm);
    native_projection(wv, x.mixed_half, v, rows, v_half, 2 * kv_cols, gemm);
    native_projection(wq, x.mixed_half, q_full, rows, q_half, 4 * q_cols, gemm);
    gemm.bf16(mixed, index_k, qsa.index_key, rows, s.idx_dim, g.n_embd, 0, 0, 0, half_input);
    gemm.bf16(mixed, index_q, qsa.index_query, rows, index_cols, g.n_embd, 0, 0, 0, half_input);

    if (k_half)
        rms_rope_rows_f16(reinterpret_cast<const uint16_t*>(q), 2 * kv_cols, s.head_dim, k, kv_cols, key_norm,
                          rows, s.n_head_kv, s.head_dim, eps, pos, rope, stream);
    else
        rms_rope_rows(k, kv_cols, s.head_dim, k, kv_cols, key_norm, rows, s.n_head_kv, s.head_dim, eps, pos, rope, stream);
    KvHostPools stage_image;
    if (stage) {
        stage_image.k_q = const_cast<int8_t*>(stage->k_q);
        stage_image.v_q = const_cast<int8_t*>(stage->v_q);
        stage_image.k_scale = const_cast<uint16_t*>(stage->k_scale);
        stage_image.v_scale = const_cast<uint16_t*>(stage->v_scale);
    }
    const auto* mirror = stage ? &stage_image : nullptr;
    if (v_half)
        kv_append_f16v(k, reinterpret_cast<const uint16_t*>(v), rows, pos, state.page_table, s.page_size,
                       nullptr, nullptr, state.k, state.v, state.k_scale, state.v_scale, stream, nullptr, mirror);
    else
        kv_append(k, v, rows, pos, state.page_table, s.page_size, nullptr, nullptr, state.k, state.v,
                  state.k_scale, state.v_scale, stream, nullptr, mirror);
    if (q_half)
        rms_rope_rows_f16(reinterpret_cast<const uint16_t*>(q_full), 4 * q_cols, 2 * s.head_dim, q, q_cols,
                          query_norm, rows, s.n_head, s.head_dim, eps, pos, rope, stream);
    else
        rms_rope_rows(q_full, 2 * q_cols, 2 * s.head_dim, q, q_cols, query_norm, rows, s.n_head, s.head_dim, eps, pos, rope, stream);
    rms_rope_rows(qsa.index_query, index_cols, s.idx_dim, qsa.index_query, index_cols, index_q_norm,
                  rows, s.idx_n_head, s.idx_dim, eps, pos, rope, stream);
    const QsaIndexerBuffers ib{state.index_tail, state.index_dead, state.index_pooled, state.index_position};
    native_qsa_indexer_append_batch(qsa.index_key, rows, pos, 0, index_k_norm, eps, ib, s, capacity, rope, stream);

    const auto complete_blocks = (pos + rows) / s.idx_block;
    const bool prepack = qsa.can_prepack(pos + rows, s.idx_block);
    if (prepack)
        qsa_pack_score_i8(state.index_pooled, qsa.index_query, complete_blocks, rows,
                          qsa.packed_key, qsa.packed_query, stream);
    diagnostics::operator_dispatch("qsa rows=%lld q=f32 q-pitch=%lld index=f32 score=%s/f32 tail=f32 score-pitch=%lld kv=int8/f16-scale attention=online-fdot2/f32 visible=steps rope=f32-fast-math",
                                   (long long)rows, (long long)q_cols, prepack ? "signed-dot4-int8" : "fdot2-f16", (long long)state.index_rows);
    const auto cap = qsa.selection_capacity;
    std::optional<QsaFixture> fixture;
    const auto sample = rows - std::min<int64_t>(8, rows);
    const bool full_fixture = pos == 0;
    if (!fixture_path.empty()) {
        // The indexer pools span the prefix, but the projected attention K/V
        // below only span this chunk. Capture those only for the cold fixture.
        if (pos + sample + 1 < cap || (full_fixture && rows % s.page_size != 0))
            throw std::runtime_error("QSA fixture needs a full selection budget and complete pages for cold K/V");
        fixture.emplace(fixture_path, static_cast<hipStream_t>(stream));
        fixture->dump("index-q.f32", qsa.index_query + sample * index_cols, rows - sample, index_cols, index_cols);
        fixture->dump("index-k.f32", state.index_pooled, (pos + rows) / s.idx_block, s.idx_dim, s.idx_dim);
        if (full_fixture) {
            fixture->dump("q.f32", q + sample * q_cols, rows - sample, q_cols, q_cols);
            fixture->dump("k.f32", k, rows, kv_cols, kv_cols);
            if (v_half) fixture->dump("v.f16", reinterpret_cast<const uint16_t*>(v), rows, kv_cols, 2 * kv_cols);
            else fixture->dump("v.f32", v, rows, kv_cols, kv_cols);
        }
    }
    for (int64_t first = 0; first < rows; first += qsa.selection_batch) {
        const auto count = std::min(qsa.selection_batch, rows - first);
        int32_t last[kStepCount];
        qsa_step_fill(last, pos + first + count - 1, s);
        const auto active = last[kStepNBid] + 1;
        const auto* steps = qsa.steps + first * kStepCount;
        const auto* queries = qsa.index_query + first * index_cols;
        // Score the live extent, not the reserved context. KV placement does
        // not change the indexer's representation or the scorer choice.
        if (prepack)
            qsa_block_scores_i8(state.index_dead, queries, qsa.packed_key,
                                qsa.packed_query + first * s.idx_n_head * qsa_score_i8_words,
                                steps, count, state.index_rows, active, qsa.scores, stream);
        else if (!qsa_block_scores_tc(state.index_pooled, state.index_dead, queries, steps,
                                      count, state.index_rows, s, qsa.scores, stream, active))
            qsa_block_scores(state.index_pooled, state.index_dead, queries, steps,
                             count, state.index_rows, s, qsa.scores, stream, active);
        qsa_block_topk_prefill(qsa.scores, steps, count, state.index_rows, cap, s, qsa.selected + first * cap, stream, active);
        if (fixture) {
            for (auto row = std::max(first, sample); row < first + count; ++row) {
                const auto name = "score-" + std::to_string(pos + row) + ".f32";
                const auto live = (pos + row + 1) / s.idx_block;
                fixture->dump(name.c_str(), qsa.scores + (row - first) * state.index_rows, 1, live, state.index_rows);
            }
        }
    }
    const auto pools = stage ? *stage : state.pools();
    qsa_pattn_batch(q, pools, qsa.selected, qsa.steps, cap, s, attn, rows, stream);
    if (fixture) {
        fixture->dump("selected.i32", qsa.selected + sample * cap, rows - sample, cap, cap);
        if (full_fixture) {
            fixture->dump("attention.f32", attn + sample * q_cols, rows - sample, q_cols, q_cols);
            fixture->pools(pools, s, rows);
        }
        std::ofstream meta(fixture->path / "fixture.json");
        meta << "{\"cells\":" << pos + rows << ",\"first_query\":" << pos + sample
             << ",\"query_heads\":" << s.n_head << ",\"kv_heads\":" << s.n_head_kv << ",\"head_dim\":" << s.head_dim
             << ",\"index_heads\":" << s.idx_n_head << ",\"index_dim\":" << s.idx_dim << ",\"block\":" << s.idx_block
             << ",\"page\":" << s.page_size << ",\"cap\":" << cap << ",\"top_k_cells\":" << s.idx_top_k
             << ",\"v_dtype\":\"" << (v_half ? "f16" : "f32") << "\",\"attention\":\"online-v2\"}\n";
        if (!meta) throw std::runtime_error("cannot write QSA fixture metadata");
    }
    if (q_half)
        gate_attn_f16(attn, reinterpret_cast<const uint16_t*>(q_full), x.normalized_gdn_half, rows, stream, 0);
    else
        gate_attn(attn, q_full, x.normalized_gdn_half, rows, stream);
    const bool out_half = half_output(wo);
    native_projection(wo, x.normalized_gdn_half, x.output, rows, out_half, 2 * wo.ne1, gemm);
    finish_attention(weights, g, rows, x, gemm, out_half, prepare_moe_norm);
}

void route_chunk(const LayerWeights& weights, const core::ModelGeometry& g, int64_t rows,
                 ChunkAttention& x, ChunkMoe& moe, ops::Projection& gemm, const diagnostics::TensorFixture* fixture) {
    const auto* input = hc_read(weights, g, rows, 1, x, gemm, fixture);
    const auto* router = bf16(weights, Role::Router);
    const ops::BF16Rows weight_rows{router, g.n_expert, g.n_embd, g.n_embd};
    const ops::F32Output scores{x.normalized_gdn, rows, g.n_expert, g.n_expert};
    // The Prefill Router selects from FP32 scores computed with FP32 accumulation.
    if (gemm.f16_raw_capable())
        gemm.project(ops::F16Rows{input, rows, g.n_embd, g.n_embd}, weight_rows, scores, ops::FloatProjection::fp32_product);
    else
        gemm.project(ops::BF16Rows{input, rows, g.n_embd, g.n_embd}, weight_rows, scores, ops::FloatProjection::fp32_product);
    prefill::route(x.normalized_gdn, moe.experts, moe.weights, rows, g.n_expert, gemm.stream());
}

bool shared_chunk(const LayerWeights& weights, const core::ModelGeometry& g, int64_t rows,
                   ChunkAttention& x, ops::Projection& gemm) {
    using namespace prefill;
    const auto& gate = weight(weights, Role::SharedGate);
    const auto& up = weight(weights, Role::SharedUp);
    const auto& down = weight(weights, Role::SharedDown);
    const auto* scale = bf16(weights, Role::SharedScale);
    auto* stream = gemm.stream();
    const bool raw = gemm.f16_raw_capable();
    native_projection(gate, x.mixed_half, x.qkv, rows, raw, gate.ne1, gemm);
    native_projection(up, x.mixed_half, x.z, rows, raw, up.ne1, gemm);
    if (raw)
        swiglu_pair_f16(reinterpret_cast<const uint16_t*>(x.qkv), reinterpret_cast<const uint16_t*>(x.z),
                        x.normalized_gdn_half, rows, stream);
    else
        swiglu_pair(x.qkv, x.z, x.normalized_gdn_half, rows, stream);
    const bool half = raw && rows > 64 && down.ne0 * down.ne1 <= gemm.scratch_elems();
    native_projection(down, x.normalized_gdn_half, x.convolved, rows, half, 2 * down.ne1, gemm);
    if (raw && g.n_embd % 256 == 0)
        sh_gate_dot_f16_bf16(x.mixed_half, scale, x.down, rows, g.n_embd, stream);
    else
        gemm.bf16(x.mixed_bf16, scale, x.down, rows, 1, g.n_embd);
    return half;
}

void finish_experts(const core::ModelGeometry& g, int64_t rows, bool shared_half,
                    ChunkAttention& x, const ChunkMoe& moe, void* stream, [[maybe_unused]] bool materialize_combined) {
    const auto n = g.n_embd, k = g.n_expert_used;
    const ops::GroupedReduction routes{{moe.down_rows, rows * k, n, n}, {moe.weights, rows, k, k},
                                        moe.row_for_route, x.down};
    const ops::F32Output output{x.output, rows, n, n};
    const auto finish = [&](auto shared) {
#if defined(STRATA_HIP_GFX906)
        // The fixture saves the combined row as well as the updated residual.
        const ops::HcWrite hc{{x.residual, rows, g.hc_dim(), g.hc_dim()}, {x.inject, rows, g.hc, g.hc}};
        if (!materialize_combined && ops::try_combine_experts_hc(routes, shared, hc, stream)) return;
#endif
        ops::combine_experts(routes, shared, output, stream);
        prefill::gr_write(x.residual, x.output, x.inject, g.hc, rows, stream);
    };
    if (shared_half)
        finish(ops::F16Rows{reinterpret_cast<const uint16_t*>(x.convolved), rows, n, 2 * n});
    else
        finish(ops::F32Rows{x.convolved, rows, n, n});
}

}  // namespace strata::model::qwen4
