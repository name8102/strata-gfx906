#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/model/qwen4/input.hpp"

#include <memory>
#include <span>

namespace strata::core { struct ModelGeometry; }
namespace strata::kernels { struct RopeScaling; }
namespace strata::state { class ResidentSequence; }

namespace strata::runtime {

class Dflash2Decoder;

class ConversationStore {
public:
    ConversationStore(uint64_t budget, std::vector<core::SessionModelFile> inputs, const kernels::RopeScaling& rope,
                      std::string draft_vocab, bool kv_stats);
    void set_draft(Dflash2Decoder* draft) { draft_ = draft; }
    std::unique_ptr<ConversationStore> make_lane() const;
    void park_lane(state::ResidentSequence& sequence, const core::ModelGeometry& geometry);
    void suspend(state::ResidentSequence& sequence, const core::ModelGeometry& geometry);
    void resume(state::ResidentSequence& sequence, const core::ModelGeometry& geometry);
    bool suspended() const { return !suspended_.live.ids.empty(); }

    // Select the deepest complete state that prefixes the requested tokens.
    // Park the current state if another conversation needs the device binding.
    bool select(state::ResidentSequence& sequence, const core::ModelGeometry& geometry,
                const std::vector<int32_t>& prompt, std::span<const model::qwen4::ImageGrid> grids,
                bool require_prediction = true);
    size_t save(const std::string& path, state::ResidentSequence& sequence, const core::ModelGeometry& geometry);
    size_t restore(const std::string& path, state::ResidentSequence& sequence, const core::ModelGeometry& geometry);
    void checkpoint(state::ResidentSequence& sequence, const core::ModelGeometry& geometry);
    int64_t last_checkpoint() const { return checkpoints_.empty() ? 0 : checkpoints_.back().ids.size(); }
    void invalidate_live_reuse() { cache_->limit_reuse(0); next_logits.clear(); checkpoints_.clear(); images.clear(); }
    std::vector<float> next_logits;
    std::vector<model::qwen4::ImageGrid> images;

private:
    ConversationStore(const ConversationStore& source);
    const core::SessionFileIdentity& identity();
    std::shared_ptr<core::ConversationCache> cache_;
    // The active sequence is not an evictable branch, including while the GPU is absent.
    core::SavedConversation suspended_;
    // Running-state boundaries; every checkpoint uses the live sequence's KV.
    std::vector<core::ConversationCheckpoint> checkpoints_;
    std::vector<core::SessionModelFile> inputs_;
    std::string draft_vocab_;
    std::optional<core::SessionFileIdentity> identity_;
    std::optional<uint64_t> full_draft_head_model_key_;
    uint64_t config_key_;
    Dflash2Decoder* draft_ = nullptr;
    const bool kv_stats_;
};

}  // namespace strata::runtime
