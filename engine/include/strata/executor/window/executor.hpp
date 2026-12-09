#pragma once

#include "strata/state/resident_sequence.hpp"

#include <memory>
#include <span>

namespace strata::core { class ExpertCache; }
namespace strata::model::qwen4 { struct ModelView; }

namespace strata::executor {

class WindowExecutor {
public:
    WindowExecutor(const model::qwen4::ModelView& model, state::ResidentSequence& sequence,
                   core::ExpertCache& experts, void* compute, bool graph);
    ~WindowExecutor();
    WindowExecutor(const WindowExecutor&) = delete;
    WindowExecutor& operator=(const WindowExecutor&) = delete;

    std::span<const float> append(int32_t token);
    // Verification leaves a pending window. Only commit publishes the accepted
    // prefix; logits are token-major and remain valid until the next window.
    std::span<const float> verify(std::span<const int32_t> tokens);
    void commit(int accepted);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::executor
