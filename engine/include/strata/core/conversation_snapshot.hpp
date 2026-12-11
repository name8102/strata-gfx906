#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/state/resident_sequence.hpp"
#include <string>

namespace strata::core {

struct ConversationView {
    const std::vector<int32_t>& ids;
    const std::vector<ConversationImageKey>& images;
    const std::vector<ConversationCheckpoint>& checkpoints;
};

// Synchronous images of committed state. These calls drain device work before
// reading or replacing sequence storage. They do not own executor resources.
bool conversation_checkpoint_save(ConversationCheckpoint&, const state::ResidentSequence&,
                                  const ModelGeometry&, std::string& error);
bool conversation_checkpoint_restore(const ConversationCheckpoint&, state::ResidentSequence&,
                                     const ModelGeometry&, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse&, const ConversationView&,
                                         const state::ResidentSequence&, const ModelGeometry&,
                                         size_t& bytes, std::string& error);
bool conversation_snapshot_save(SavedConversation&, const ConversationView&, const state::ResidentSequence&,
                                const ModelGeometry&, std::string& error, ConversationKvReuse reuse = {},
                                size_t* reused_bytes = nullptr);
// Sources borrow raw storage until session_file_write returns; the sequence
// must stay idle. This does not allocate a second host KV image.
bool conversation_snapshot_sources(SavedConversation&, std::vector<SessionKvSource>&, const ConversationView&,
                                   const state::ResidentSequence&, const ModelGeometry&, std::string& error);
bool conversation_session_read_limits(SessionReadLimits&, const state::ResidentSequence&, const ModelGeometry&,
                                      uint64_t max_tokens, uint64_t max_checkpoints, std::string& error);

// Use only with a validated donor. This shares host allocations; it does not
// read or write the active device binding.
ConversationKvReuse conversation_snapshot_borrow_kv(const SavedConversation&, const state::ResidentSequence&,
                                                    const ModelGeometry&, int64_t upto);

// Extents proven identical by allocation identity and the active sequence's write boundary.
using ConversationKvPrefix = std::vector<std::array<size_t, 5>>;
ConversationKvPrefix conversation_snapshot_shared_kv(const SavedConversation&, const ConversationKvReuse& active,
                                                       const state::ResidentSequence&, const ModelGeometry&, int64_t upto);
struct ConversationRestoreTiming {
    size_t shared = 0, host = 0, device = 0;
    double kv_seconds = 0, running_seconds = 0;
};
// Release the synchronous snapshot worker's current-thread transfer scratch.
void release_conversation_copy_resources();

enum class ConversationRestore { restored, invalid, transfer_failed };
// Validate the entire image before writing. A transfer failure may leave partial
// state: the caller must not continue inference. Both restore the running
// state and publish the tokens for the selected extent.
ConversationRestore conversation_snapshot_restore(const SavedConversation&, state::ResidentSequence&,
                                                   const ModelGeometry&, std::string& error,
                                                   const ConversationKvPrefix& shared = {}, ConversationRestoreTiming* timing = nullptr);
ConversationRestore conversation_snapshot_restore_at(const SavedConversation&, const ConversationCheckpoint&,
                                                      state::ResidentSequence&, const ModelGeometry&, std::string& error,
                                                      const ConversationKvPrefix& shared = {}, ConversationRestoreTiming* timing = nullptr);

}  // namespace strata::core
