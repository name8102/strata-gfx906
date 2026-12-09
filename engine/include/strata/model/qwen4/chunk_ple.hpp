#pragma once

#include "strata/kernels/ple.hpp"
#include "strata/model/qwen4/chunk_attention.hpp"

namespace strata::core { class WeightTable; }

namespace strata::model::qwen4 {

kernels::PleWeights bind_ple(const core::WeightTable& weights);
void ple_chunk(const kernels::PleWeights& weights, const core::ModelGeometry& geometry, int64_t rows,
               const float* embedding, float* history, ChunkAttention& chunk, ops::Projection& gemm);

}  // namespace strata::model::qwen4
