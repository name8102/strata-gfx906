#pragma once

#include "strata/core/conversation_file.hpp"

#include <span>

namespace strata::core { struct ModelGeometry; }
namespace strata::kernels { struct RopeScaling; }
namespace strata::state { class ResidentSequence; }

namespace strata::runtime {

class Dflash2Decoder;

class ConversationStore {
public:
    ConversationStore(uint64_t budget, std::vector<core::SessionModelFile> inputs, const kernels::RopeScaling& rope,
                      Dflash2Decoder* draft);

    // Select the deepest complete state that prefixes the requested tokens.
    // Park the current state if another conversation needs the device binding.
    bool select(state::ResidentSequence& sequence, const core::ModelGeometry& geometry,
                const std::vector<int32_t>& prompt);
    size_t save(const std::string& path, state::ResidentSequence& sequence, const core::ModelGeometry& geometry);
    size_t restore(const std::string& path, state::ResidentSequence& sequence, const core::ModelGeometry& geometry);
    void checkpoint(state::ResidentSequence& sequence, const core::ModelGeometry& geometry);
    void invalidate_live_reuse() { cache_.limit_reuse(0); next_logits.clear(); checkpoints_.clear(); }
    std::vector<float> next_logits;

private:
    const core::SessionFileIdentity& identity();
    core::ConversationCache cache_;
    // One turn boundary, sharing all K/V pages with the complete live state.
    std::vector<core::ConversationCheckpoint> checkpoints_;
    std::vector<core::SessionModelFile> inputs_;
    std::optional<core::SessionFileIdentity> identity_;
    uint64_t config_key_;
    Dflash2Decoder* draft_;
};

}  // namespace strata::runtime
