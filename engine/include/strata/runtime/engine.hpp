#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strata::state { class ResidentSequence; class RopeTables; }
namespace strata::executor { class WindowExecutor; }

namespace strata::runtime {

struct EngineConfig {
    std::string pack;
    std::string model;
    std::string ple;
    std::string expert_profile;
    int64_t context_cells = 33024;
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

private:
    friend class EngineBuilder;
    InferenceEngine();
    struct Model;
    struct ExpertMemory;
    struct ExecutionContext;
    std::unique_ptr<Model> model_;
    std::unique_ptr<ExpertMemory> experts_;
    std::unique_ptr<state::RopeTables> rope_;
    std::unique_ptr<state::ResidentSequence> sequence_;
    std::unique_ptr<ExecutionContext> execution_;
    std::unique_ptr<executor::WindowExecutor> window_;
    LoadInfo info_;
};

class EngineBuilder {
public:
    static std::unique_ptr<InferenceEngine> build(const EngineConfig& config);
};

}  // namespace strata::runtime
