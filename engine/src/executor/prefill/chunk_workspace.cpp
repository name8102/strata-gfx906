#include "strata/executor/prefill/chunk_workspace.hpp"

#include "strata/core/layout.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/prefill/i8_group.hpp"
#include "strata/prefill/kernels.hpp"

#include <stdexcept>

namespace strata::executor {
namespace {

constexpr int64_t kDenseElements = 32ll << 20;
constexpr uint64_t kDenseWorkspace = 32ull << 20;
constexpr int64_t kSelectionBatch = 256;
constexpr int64_t kAttentionBatch = 32;

template <class T> T* at(void* base, uint64_t offset) {
    return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + offset);
}

}  // namespace

ChunkWorkspace::ChunkWorkspace(const core::ModelGeometry& g, int64_t rows, int64_t capacity, bool side_dequant)
    : side_dequant_(side_dequant) {
    if (rows < 1 || rows > 8192) throw std::invalid_argument("prefill workspace requires 1 to 8192 rows");
    const auto take = [&](Buffer buffer, uint64_t bytes) {
        offsets_[buffer] = bytes_;
        bytes_ = (bytes_ + bytes + 255) & ~255ull;
    };
    const auto fp32 = [&](Buffer buffer, int64_t columns) { take(buffer, rows * columns * sizeof(float)); };
    const auto fp16 = [&](Buffer buffer, int64_t columns) { take(buffer, rows * columns * sizeof(uint16_t)); };
    take(Tokens, rows * sizeof(int32_t));
    fp32(Embedding, g.n_embd);
    fp32(Residual, g.hc_dim());
    fp32(RowScale, g.hc);
    fp16(Normalized, g.hc_dim());
    fp32(Down, g.hc_lr);
    fp16(Activated, g.hc_lr);
    fp32(Up, g.hc_dim());
    fp32(Inject, g.hc);
    fp32(Mixed, g.n_embd);
    fp16(MixedBf16, g.n_embd);
    fp16(MixedHalf, g.n_embd);
    fp32(Qkv, g.ssm_conv_channels);
    fp32(Z, g.ssm_value_dim);
    fp32(AlphaBeta, 2 * g.ssm_v_heads);
    fp32(Gate, g.ssm_v_heads);
    fp32(Beta, g.ssm_v_heads);
    fp32(Convolved, g.ssm_conv_channels);
    fp32(GdnNorm, g.ssm_value_dim);
    fp16(GdnNormHalf, g.ssm_value_dim);
    fp32(Output, g.n_embd);
    const auto s = core::qsa_shapes(g);
    if (2 * s.n_head * s.head_dim > g.ssm_conv_channels || s.n_head * s.head_dim > g.ssm_value_dim ||
        2 * s.n_head_kv * s.head_dim > g.ssm_conv_channels)
        throw std::invalid_argument("QSA cannot reuse the GDN projection rows for this geometry");
    fp32(IndexKey, s.idx_dim);
    fp32(IndexQuery, s.idx_n_head * s.idx_dim);
    take(Scores, kSelectionBatch * (capacity / s.idx_block + 2) * sizeof(float));
    selection_capacity_ = kernels::qsa_selection_width(kernels::kTopkMaxCells, s);
    take(Selected, rows * selection_capacity_ * sizeof(int32_t));
    take(Steps, rows * kernels::kStepCount * sizeof(int32_t));
    attention_scratch_floats_ = kAttentionBatch * kernels::qsa_decode_attn_scratch_floats(selection_capacity_, s);
    take(AttentionScratch, attention_scratch_floats_ * sizeof(float));
    const auto routes = rows * g.n_expert_used;
    take(Experts, routes * sizeof(int32_t));
    take(RouteWeights, routes * sizeof(float));
    take(GroupTokens, routes * sizeof(int32_t));
    take(RouteRows, routes * sizeof(int32_t));
    take(Identity, routes * sizeof(int32_t));
    take(Activation, rows * (g.n_embd / 32) * 36);
    take(GroupRecord, prefill::i8grp::kRecBytes);
    take(ExpertScratch, routes * 2 * g.n_ff * sizeof(float));
    take(DownRows, routes * g.n_embd * sizeof(float));
    take(DenseScratch, kDenseElements * sizeof(uint16_t));
    take(DenseWorkspace, kDenseWorkspace);
    if (side_dequant_) take(SideScratch, kDenseElements * sizeof(uint16_t));
}

model::qwen4::ChunkAttention ChunkWorkspace::bind(void* base, uint64_t capacity, void* stream,
                                                  prefill::Gemm& gemm) const {
    if (!base || capacity < bytes_ || reinterpret_cast<uintptr_t>(base) % 256)
        throw std::invalid_argument("prefill workspace does not fit its aligned arena");
    const auto f = [&](Buffer b) { return at<float>(base, offsets_[b]); };
    const auto h = [&](Buffer b) { return at<uint16_t>(base, offsets_[b]); };
    std::string err;
    if (!gemm.init_external(stream, h(DenseScratch), kDenseElements, f(DenseWorkspace), kDenseWorkspace, err) ||
        !gemm.set_dequant_side(side_dequant_ ? h(SideScratch) : nullptr, err))
        throw std::runtime_error(err);
    const bool f16_io = prefill::prompt_f16();
    gemm.set_f16_io(f16_io);
    prefill::set_act_f16(f16_io);
    return {f(Residual), f(RowScale), h(Normalized), f(Down), h(Activated), f(Up), f(Inject), f(Mixed),
            h(MixedBf16), h(MixedHalf), f(Qkv), f(Z), f(AlphaBeta), f(Gate), f(Beta), f(Convolved),
            f(GdnNorm), h(GdnNormHalf), f(Output)};
}

model::qwen4::ChunkQsa ChunkWorkspace::qsa(void* base) const {
    return {at<float>(base, offsets_[IndexKey]), at<float>(base, offsets_[IndexQuery]), at<float>(base, offsets_[Scores]),
            at<int32_t>(base, offsets_[Selected]), at<int32_t>(base, offsets_[Steps]),
            at<float>(base, offsets_[AttentionScratch]), attention_scratch_floats_, kSelectionBatch, kAttentionBatch,
            selection_capacity_};
}

model::qwen4::ChunkMoe ChunkWorkspace::moe(void* base) const {
    return {at<int32_t>(base, offsets_[Experts]), at<float>(base, offsets_[RouteWeights]),
            at<int32_t>(base, offsets_[GroupTokens]), at<int32_t>(base, offsets_[RouteRows]),
            at<int32_t>(base, offsets_[Identity]), at<uint8_t>(base, offsets_[Activation]),
            at<uint8_t>(base, offsets_[GroupRecord]), at<float>(base, offsets_[ExpertScratch]),
            at<float>(base, offsets_[DownRows])};
}

int32_t* ChunkWorkspace::tokens(void* base) const { return at<int32_t>(base, offsets_[Tokens]); }
float* ChunkWorkspace::embedding(void* base) const { return at<float>(base, offsets_[Embedding]); }

}  // namespace strata::executor
