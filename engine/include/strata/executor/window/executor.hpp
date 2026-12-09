#pragma once

#include "strata/state/resident_sequence.hpp"
#include "strata/model/qwen4/taps.hpp"

#include <memory>
#include <span>

namespace strata::core { class ExpertCache; }
namespace strata::model::qwen4 { struct ModelView; }

namespace strata::executor {

class WindowExecutor {
public:
    WindowExecutor(const model::qwen4::ModelView& model, state::ResidentSequence& sequence,
                   core::ExpertCache& experts, void* compute, bool graph, bool greedy = false,
                   model::qwen4::TargetTaps taps = {});
    ~WindowExecutor();
    static uint64_t workspace_bytes(const core::ModelGeometry& geometry, int64_t capacity, int64_t expert_slots);
    WindowExecutor(const WindowExecutor&) = delete;
    WindowExecutor& operator=(const WindowExecutor&) = delete;

    std::span<const float> append(int32_t token);
    // Verification leaves a pending window. Only commit publishes the accepted
    // prefix; logits are token-major and remain valid until the next window.
    std::span<const float> verify(std::span<const int32_t> tokens);
    // In greedy mode only the target picks are copied back.
    std::span<const int32_t> pick(std::span<const int32_t> tokens, bool self_commit);
    void commit(int accepted);
    bool pending() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::executor
