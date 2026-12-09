#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strata::state { class ResidentSequence; class RopeTables; }
namespace strata::executor { class WindowExecutor; }

namespace strata::runtime {

class Dflash2Decoder;

struct EngineConfig {
    std::string pack;
    std::string model;
    std::string ple;
    std::string expert_profile;
    std::string draft_model;
    bool draft_block_input = true;
    int64_t context_cells = 33024;
    bool graph = true;
    uint64_t reserve_bytes = 448ull << 20;
};

struct LoadInfo {
    std::string device;
    int64_t layers = 0;
    uint64_t dense_bytes = 0;
    uint64_t ple_rows = 0;
    uint64_t sequence_bytes = 0;
    int64_t context_cells = 0;
    int64_t resident_experts = 0;
    int64_t total_experts = 0;
};

struct Generation {
    std::vector<int32_t> tokens;
    int proposed = 0;
    int accepted = 0;
    int windows = 0;
    double prefill_seconds = 0;
    double decode_seconds = 0;
};

class InferenceEngine {
public:
    ~InferenceEngine();
    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;
    const LoadInfo& load_info() const;
    // Starts a cold sequence and returns the final prompt row's logits.
    std::vector<float> prefill(std::span<const int32_t> tokens);
    // Commits one fixed token. The returned row is valid until the next call.
    std::span<const float> decode(int32_t token);
    std::span<const float> verify(std::span<const int32_t> tokens);
    void commit(int accepted);
    Generation generate(std::span<const int32_t> prompt, int max_new, int max_width, double draft_confidence);
    // Diagnostic only: hash the effective sequence, not spare or rejected rows.
    uint64_t state_fingerprint() const;
    static constexpr int max_window = 8;

private:
    friend class EngineBuilder;
    InferenceEngine();
    executor::WindowExecutor& window();
    void start_sequence(std::span<const int32_t> prompt);
    struct Model;
    struct ExpertMemory;
    struct ExecutionContext;
    std::unique_ptr<Model> model_;
    std::unique_ptr<ExpertMemory> experts_;
    std::unique_ptr<state::RopeTables> rope_;
    std::unique_ptr<state::ResidentSequence> sequence_;
    std::unique_ptr<ExecutionContext> execution_;
    std::unique_ptr<Dflash2Decoder> drafter_;
    std::unique_ptr<executor::WindowExecutor> window_;
    LoadInfo info_;
    bool graph_ = true;
};

class EngineBuilder {
public:
    static std::unique_ptr<InferenceEngine> build(const EngineConfig& config);
};

}  // namespace strata::runtime
