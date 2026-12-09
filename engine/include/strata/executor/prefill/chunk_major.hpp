#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace strata::core { class ArenaExpertSource; class ExpertCache; }
namespace strata::model::qwen4 { struct ModelView; }
namespace strata::state { class ResidentSequence; }

namespace strata::executor {

std::vector<float> run_chunk_major(std::span<const int32_t> tokens, const model::qwen4::ModelView& model,
                                    state::ResidentSequence& sequence, core::ArenaExpertSource& source,
                                    core::ExpertCache& cache, void* compute);

}  // namespace strata::executor
