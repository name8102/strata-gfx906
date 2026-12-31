#pragma once

#include "strata/backend/hip/gemm_config.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/model/qwen4/input.hpp"

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strata::core { class DeviceArena; }
namespace strata::state { class ResidentSequence; class ResidentSequenceLayout; }
namespace strata::executor { class WindowExecutor; }

namespace strata::runtime {

class Dflash2Decoder;
class ConversationStore;

struct DiagnosticsConfig {
    bool kv_stats = false;
    bool decode_timing = false;
    bool trace_operators = false;
    std::string qsa_fixture;
    int qsa_fixture_layer = -1;
    bool qsa_fixture_last = false;
    std::string moe_fixture;
    int moe_fixture_layer = -1;
};

struct EngineConfig {
    std::string pack;
    std::string model;
    std::string ple;
    std::string expert_profile;
    std::string draft_model;
    std::string draft_vocab;  // Empty uses the full target head.
    bool draft_block_input = true;
    int64_t context_cells = 33024;
    int64_t resident_kv_cells = 0;  // Zero means all logical cells.
    bool graph = true;
    uint64_t reserve_bytes = 448ull << 20;
    uint64_t session_cache_bytes = 0;
    backend::hip::GemmConfig gemm;
    DiagnosticsConfig diagnostics;
};

struct LoadInfo {
    std::string device;
    int64_t layers = 0;
    uint64_t dense_bytes = 0;
    uint64_t ple_rows = 0;
    uint64_t sequence_bytes = 0;
    uint64_t host_kv_bytes = 0;
    int64_t context_cells = 0;
    int64_t resident_kv_cells = 0;
    int64_t resident_experts = 0;
    int64_t total_experts = 0;
    int64_t embedding_width = 0;
};

struct GenerationEvents {
    std::function<bool()> cancelled;
    std::function<void(int64_t)> resumed;
    std::function<void(int64_t)> prompt_progress;
    std::function<void(int32_t)> token;
    std::function<void(std::span<const float>)> first_logits;
    // True when another request can use the device at the next Prefill boundary.
    std::function<bool()> prefill_yield;
    std::function<int()> window_budget;
    std::function<int()> prefill_budget;
};

struct Generation {
    enum class Finish { length, stop, cancelled };
    Finish finish = Finish::length;
    int64_t prompt_read = 0;
    std::vector<int32_t> tokens;
    int proposed = 0;
    int accepted = 0;
    int windows = 0;
    int64_t reused = 0;
    double prefill_seconds = 0;
    double decode_seconds = 0;
};

class InferenceEngine {
public:
    ~InferenceEngine();
    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;
    const LoadInfo& load_info() const;
    // Allocate the fixed generation binding and capture the long graphs before serving requests.
    void prepare_generation(int max_width);
    // Starts a cold sequence and returns the final prompt row's logits.
    std::vector<float> prefill(std::span<const int32_t> tokens);
    // Append only the suffix of the best matching committed prefix. An exact
    // match has no new logits. `reused` includes RAM/SSD and live prefixes.
    std::vector<float> prefill_reusing(const std::vector<int32_t>& tokens, int64_t& reused,
                                       std::span<const model::qwen4::ImageInput> images = {});
    size_t save_session(const std::string& path);
    size_t restore_session(const std::string& path);
    int64_t committed() const;
    // Commits one fixed token. The returned row is valid until the next call.
    std::span<const float> decode(int32_t token);
    std::span<const float> verify(std::span<const int32_t> tokens);
    void commit(int accepted);
    // nullopt selects the MI50 cost policy for greedy verification.
    // Numeric thresholds use the cumulative probability (0: full width).
    Generation generate(std::span<const int32_t> prompt, int max_new, int max_width, std::optional<double> draft_confidence,
                        bool reuse_prefix = false, const GenerationEvents& events = {},
                        const kernels::SamplerParams* sampling = nullptr, int64_t turn_prefix = 0,
                        std::span<const model::qwen4::ImageInput> images = {}, int64_t shared_prefix = 0);
    // Diagnostic only: hash the effective sequence, not spare or rejected rows.
    uint64_t state_fingerprint() const;
    uint64_t draft_context_fingerprint() const;
    void report_kv_stats() const;
    static constexpr int max_window = 8;

private:
    int verify_width_cap_ = max_window;
    friend class ModelResidency;
    friend class GenerationQueue;
    struct GenerationWork;
    GenerationWork generate_steps(std::span<const int32_t> prompt, int max_new, int max_width, std::optional<double> draft_confidence,
                                   bool reuse_prefix, const GenerationEvents& events,
                                   const kernels::SamplerParams* sampling, int64_t turn_prefix,
                                   std::span<const model::qwen4::ImageInput> images, int64_t shared_prefix);
    struct HostModel;
    InferenceEngine();
    executor::WindowExecutor& window();
    executor::WindowExecutor& generation_window();
    std::vector<float> append_prompt(std::span<const int32_t> tokens, std::span<const model::qwen4::ImageInput> images = {});
    std::vector<model::qwen4::ImageGrid> validate_images(std::span<const int32_t> prompt,
        std::span<const model::qwen4::ImageInput> images) const;
    void bind_image_positions();
    void start_sequence(std::span<const int32_t> prompt);
    void validate_prompt(std::span<const int32_t> prompt) const;
    void bind_sequence();
    void discard_sequence();
    void require_committed_window() const;
    struct Model;
    struct ExpertMemory;
    struct ExecutionContext;
    HostModel* host_ = nullptr;
    std::unique_ptr<Model> model_;
    std::unique_ptr<ExpertMemory> experts_;
    std::unique_ptr<state::ResidentSequenceLayout> sequence_layout_;
    std::unique_ptr<state::ResidentSequence> sequence_;
    std::unique_ptr<ExecutionContext> execution_;
    std::unique_ptr<Dflash2Decoder> drafter_;
    std::unique_ptr<model::qwen4::ImagePositions> image_positions_;
    const int32_t* active_positions_ = nullptr;
    std::unique_ptr<core::DeviceArena> generation_taps_;
    bool auxiliary_generation_ = false;
    float* generation_taps();
    std::unique_ptr<executor::WindowExecutor> window_;
    std::unique_ptr<executor::WindowExecutor> greedy_window_;
    ConversationStore* conversations_ = nullptr;
    LoadInfo info_;
    bool graph_ = true;
    DiagnosticsConfig diagnostics_;
};

struct GenerationRequest {
    std::vector<int32_t> prompt;
    std::vector<model::qwen4::ImageInput> images;
    std::optional<kernels::SamplerParams> sampling;
    int max_new = 0;
    int max_width = InferenceEngine::max_window;
    std::optional<double> draft_confidence = 0;
    int64_t turn_prefix = 0, shared_prefix = 0;
    GenerationEvents events;
    std::function<void(Generation)> done;
    std::function<void(std::exception_ptr)> failed;
};

// One device owner. Poll between complete GPU work units; no caller accesses an
// engine directly while its queue has requests. A false admission leaves the input intact.
class GenerationQueue {
public:
    explicit GenerationQueue(InferenceEngine& engine);
    ~GenerationQueue();
    bool admit(GenerationRequest& request);
    bool active() const;
    void step();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Single owner of device residency. The caller serializes all transitions and inference.
class ModelResidency {
public:
    explicit ModelResidency(EngineConfig config);
    ~ModelResidency();
    InferenceEngine& load(int generation_width = 0);
    void suspend();
    bool resident() const { return engine_ != nullptr; }

private:
    EngineConfig config_;
    std::unique_ptr<InferenceEngine::HostModel> host_;
    std::unique_ptr<InferenceEngine> engine_;
};

}  // namespace strata::runtime
