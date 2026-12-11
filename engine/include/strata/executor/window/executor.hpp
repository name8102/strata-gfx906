#pragma once

#include "strata/kernels/sampler.hpp"
#include "strata/state/resident_sequence.hpp"
#include "strata/model/qwen4/taps.hpp"

#include <memory>
#include <span>
#include <stdexcept>

namespace strata::core { class ExpertCache; }
namespace strata::model::qwen4 { struct ModelView; }

namespace strata::executor {

// The graph was not launched. verify_and_commit captures both graphs before launching either,
// so this error allows a narrower retry without rolling back state.
class WindowCaptureOutOfMemory : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class WindowExecutor {
public:
    WindowExecutor(const model::qwen4::ModelView& model, state::ResidentSequence& sequence,
                   core::ExpertCache& experts, void* compute, bool graph, bool greedy = false,
                   model::qwen4::TargetTaps taps = {}, bool kv_timing = false);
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
    // Sample target rows at their absolute positions, then commit the matching prefix on the device.
    // Each draw counts only the history visible at that row. Bit i of stop_rows refers to tokens[i].
    kernels::VerifiedPrefix verify_and_commit(std::span<const int32_t> tokens, const kernels::SamplerParams* sampling,
                                             std::span<const int32_t> history, uint32_t stop_rows);
    struct BatchItem {
        WindowExecutor* executor;
        std::span<const int32_t> tokens;
        const kernels::SamplerParams* sampling = nullptr;
        std::span<const int32_t> history = {};
        uint32_t stop_rows = 0;
        bool prompt = false;
        const int32_t* rotary_positions = nullptr;
        kernels::VerifiedPrefix result{};
    };
    static constexpr int max_batch_rows = 16;
    class BatchWorkspace {
    public:
        explicit BatchWorkspace(bool graphs);
        ~BatchWorkspace();
        void forget(const WindowExecutor& executor);
        void clear();

    private:
        friend class WindowExecutor;
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
    // Pack independent sequences into one target Window. Attention and commit are per sequence;
    // the resident Router, MoE and head run on the packed rows. All items use one model and stream.
    static void batch_and_commit(std::span<BatchItem> items, BatchWorkspace& workspace);
    // Access a row from the last compute Window, or sample a saved prediction.
    std::vector<float> read_logits(int row);
    int32_t sample(int row, kernels::SamplerParams params, std::span<const int32_t> history,
                   std::span<const float> saved = {});
    void commit(int accepted);
    bool pending() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::executor
