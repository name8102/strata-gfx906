#pragma once

#include "strata/core/conversation_snapshot.hpp"
#include <array>

namespace strata::core::conversation_detail {

std::array<uint64_t, 5> kv_part_sizes(const state::ResidentSequence&, const ModelGeometry&, int64_t upto);
bool kv_capture_bytes(const ConversationKv&, const state::ResidentSequence&, const ModelGeometry&,
                      int64_t upto, int64_t unchanged, size_t& bytes, std::string& error);
ConversationKv kv_borrow(const ConversationKv&, const state::ResidentSequence&, const ModelGeometry&, int64_t upto);
bool kv_validate(const ConversationKv&, const state::ResidentSequence&, const ModelGeometry&,
                 int64_t upto, std::string& error);
bool kv_save(ConversationKv&, const state::ResidentSequence&, const ModelGeometry&, int64_t layer,
             int64_t upto, int64_t unchanged, size_t* reused, std::string& error);
bool kv_restore(const ConversationKv&, const state::ResidentSequence&, const ModelGeometry&, int64_t layer,
                int64_t upto, std::string& error, const std::array<size_t, 5>& skip, ConversationRestoreTiming* timing);
bool kv_source(SessionKvSource&, const state::ResidentSequence&, const ModelGeometry&, int64_t layer,
               int64_t upto, std::string& error);

}  // namespace strata::core::conversation_detail
