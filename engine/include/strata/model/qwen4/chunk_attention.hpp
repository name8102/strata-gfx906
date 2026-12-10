#pragma once

#include "strata/core/geometry.hpp"
#include "strata/model/qwen4/weights.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strata::diagnostics { struct TensorFixture; }
namespace strata::ops { class Projection; }
namespace strata::state { struct ResidentQsa; }
namespace strata::kernels { struct QsaAttnPools; struct RopeScaling; }

namespace strata::model::qwen4 {

// Views carved once from the active chunk's workspace. All rows are packed,
// except for the explicitly pitched half images consumed by HC and GDN.
struct ChunkAttention {
    float* residual;
    float* row_scale;
    uint16_t* normalized;
    float* down;
    uint16_t* activated;
    float* up;
    float* inject;
    float* mixed;
    uint16_t* mixed_bf16;
    uint16_t* mixed_half;
    float* qkv;
    float* z;
    float* ab;
    float* gate;
    float* beta;
    float* convolved;
    float* normalized_gdn;
    uint16_t* normalized_gdn_half;
    float* output;
    // Published by attention write-back and consumed once by the same layer's MoE read.
    bool moe_norm_ready = false;
};

// Attention half for a recurrent layer. The convolution ring and recurrence
// are sequence-owned; every other write goes to the active chunk.
void gdn_attention_half(const LayerWeights& weights, const core::ModelGeometry& geometry, int64_t rows,
                        float* recurrence, float* convolution, ChunkAttention& chunk, ops::Projection& gemm,
                        bool prepare_moe_norm = false);

struct ChunkQsa {
    float* index_key;
    float* index_query;
    float* scores;
    int32_t* selected;
    int32_t* steps;
    int64_t selection_batch;
    int64_t selection_capacity;
    uint32_t* packed_key = nullptr;
    uint32_t* packed_query = nullptr;
    int64_t packed_key_capacity = 0;

    bool can_prepack(int64_t cells, int64_t cells_per_block) const {
        return packed_key_capacity > 0 && cells > selection_capacity && cells / cells_per_block <= packed_key_capacity;
    }
};

void qsa_attention_half(const LayerWeights& weights, const core::ModelGeometry& geometry,
                        int64_t position, int64_t rows, int64_t capacity, const state::ResidentQsa& state,
                        const kernels::RopeScaling& rope, ChunkAttention& chunk, ChunkQsa& qsa, ops::Projection& gemm,
                        const kernels::QsaAttnPools* stage = nullptr, std::string_view fixture_path = {},
                        bool prepare_moe_norm = false);

struct ChunkMoe {
    int32_t* experts;
    float* weights;
    int32_t* grouped_tokens;
    int32_t* row_for_route;
    int32_t* identity;
    uint8_t* activation;
    uint8_t* group_record;
    float* expert_scratch;
    size_t expert_scratch_bytes;
    float* down_rows;
};

void route_chunk(const LayerWeights& weights, const core::ModelGeometry& geometry, int64_t rows,
                 ChunkAttention& chunk, ChunkMoe& moe, ops::Projection& gemm,
                 const diagnostics::TensorFixture* fixture = nullptr);
bool shared_chunk(const LayerWeights& weights, const core::ModelGeometry& geometry, int64_t rows,
                   ChunkAttention& chunk, ops::Projection& gemm);
void finish_experts(const core::ModelGeometry& geometry, int64_t rows, bool shared_half,
                    ChunkAttention& chunk, const ChunkMoe& moe, void* stream, bool materialize_combined);

}  // namespace strata::model::qwen4
