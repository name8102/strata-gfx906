#pragma once

#include "strata/model/qwen4/chunk_attention.hpp"
#include "strata/ops/projection.hpp"

namespace strata::executor {

// Sizes and binds the buffers used by the recurrent attention half. The
// executor supplies the arena, which can be an expert-cache loan.
class ChunkWorkspace {
public:
    ChunkWorkspace(const core::ModelGeometry& geometry, int64_t rows, int64_t sequence_capacity,
                   int64_t prompt_end);
    uint64_t bytes() const { return bytes_; }
    int64_t packed_key_capacity() const { return packed_key_capacity_; }
    model::qwen4::ChunkAttention bind(void* base, uint64_t capacity, void* stream, ops::Projection& gemm) const;
    model::qwen4::ChunkQsa qsa(void* base) const;
    model::qwen4::ChunkMoe moe(void* base) const;
    int32_t* tokens(void* base) const;
    float* embedding(void* base) const;

private:
    enum Buffer {
        Tokens, Embedding, Residual, RowScale, Normalized, Down, Activated, Up, Inject, Mixed, MixedBf16,
        MixedHalf, Qkv, Z, AlphaBeta, Gate, Beta, Convolved, GdnNorm, GdnNormHalf, Output,
        IndexKey, IndexQuery, Scores, Selected, Steps, AttentionScratch, Experts, RouteWeights,
        GroupTokens, RouteRows, Identity, Activation, GroupRecord, ExpertScratch, DownRows,
        DenseScratch, SideScratch, PackedKey, PackedQuery, Count
    };
    uint64_t offsets_[Count] = {};
    uint64_t bytes_ = 0;
    uint64_t attention_scratch_floats_;
    int64_t selection_capacity_;
    int64_t packed_key_capacity_ = 0;
};

}  // namespace strata::executor
