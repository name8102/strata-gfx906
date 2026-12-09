#pragma once

#include "strata/state/resident_sequence.hpp"

#include <memory>
#include <span>

namespace strata::core { class ExpertCache; }
namespace strata::model::qwen4 { struct ModelView; }

namespace strata::executor {

class WindowExecutor {
public:
    WindowExecutor(const core::ModelGeometry& geometry, int64_t capacity, core::ExpertCache& experts, void* compute);
    ~WindowExecutor();
    WindowExecutor(const WindowExecutor&) = delete;
    WindowExecutor& operator=(const WindowExecutor&) = delete;

    std::span<const float> append(int32_t token, const model::qwen4::ModelView& model, state::ResidentSequence& sequence);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::executor
