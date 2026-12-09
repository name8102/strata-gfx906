#pragma once

#include "strata/model/qwen4/chunk_attention.hpp"
#include "strata/ops/expert_weights.hpp"

#include <memory>

namespace strata::core { class ExpertCache; class ArenaExpertSource; }
namespace strata::kernels::cpu { struct ExpertLayout; }

namespace strata::executor {

class ChunkExperts {
public:
    ChunkExperts(const core::ModelGeometry& geometry, int64_t rows, const kernels::cpu::ExpertLayout& layout,
                 core::ArenaExpertSource& source, core::ExpertCache& cache, int64_t resident_slots, void* compute);
    ~ChunkExperts();
    static uint64_t staging_bytes(const kernels::cpu::ExpertLayout& layout);
    ChunkExperts(const ChunkExperts&) = delete;
    ChunkExperts& operator=(const ChunkExperts&) = delete;

    void initialize(const model::qwen4::ChunkMoe& moe);
    void run(int64_t layer, const model::qwen4::LayerWeights& weights, const ops::BoundExpertWeights& expert_weights, int64_t rows,
             model::qwen4::ChunkAttention& chunk, model::qwen4::ChunkMoe& moe, ops::Projection& gemm,
             std::string_view fixture_path = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::executor
