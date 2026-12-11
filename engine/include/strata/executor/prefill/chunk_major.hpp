#pragma once

#include "strata/model/qwen4/input.hpp"
#include "strata/model/qwen4/taps.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace strata::backend::hip { struct GemmBinding; }
namespace strata::core { class ArenaExpertSource; class ExpertCache; struct ModelGeometry; }
namespace strata::model::qwen4 { struct ModelView; }
namespace strata::state { class ResidentSequence; }

namespace strata::executor {

uint64_t max_chunk_loan_bytes(const core::ModelGeometry& geometry, int64_t capacity, bool streamed);

std::vector<float> run_chunk_major(std::span<const int32_t> tokens, const model::qwen4::ModelView& model,
                                    state::ResidentSequence& sequence, core::ArenaExpertSource& source,
                                    core::ExpertCache& cache, void* compute, backend::hip::GemmBinding* gemm, bool kv_timing,
                                    model::qwen4::TargetTaps taps = {}, int64_t first_tap = 0, bool return_logits = true,
                                    const std::function<bool(int64_t)>& stop_after_chunk = {},
                                    std::span<const model::qwen4::ImageInput> images = {}, int64_t split_at = 0);

struct PrefillItem {
    std::span<const int32_t> tokens;
    state::ResidentSequence* sequence;
    model::qwen4::TargetTaps taps;
    int64_t first_tap;
    std::span<const model::qwen4::ImageInput> images;
    const int32_t* rotary_positions;
};

// A single loan and packed expert pass for the ready chunks. Each item keeps
// its own attention, recurrent state, image positions, and commit boundary.
void run_prefill_batch(std::span<const PrefillItem> items, const model::qwen4::ModelView& model,
                       core::ArenaExpertSource& source, core::ExpertCache& cache, void* stream,
                       backend::hip::GemmBinding* gemm, bool kv_timing);

}  // namespace strata::executor
