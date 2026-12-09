#include "strata/runtime/engine.hpp"

#include "strata/core/device.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/ngram.hpp"

#include <hip/hip_runtime_api.h>

#include <cmath>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strata::runtime {
namespace {

void check(hipError_t status, const char* operation) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

struct MemoryPlan {
    uint64_t sequence_bytes = 0;
    std::vector<int64_t> slot_bytes;
};

class MemoryPlanner {
public:
    static MemoryPlan plan(const core::ModelGeometry& g, const EngineConfig& config,
                           const kernels::cpu::ExpertLayout& layout,
                           const std::vector<std::pair<int32_t, int32_t>>& ranked) {
        MemoryPlan plan;
        // This first configuration keeps the whole sequence in resident INT8 KV.
        const auto qsa = g.n_qsa_layers();
        const auto recurrent = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
        const auto conv = g.ssm_conv_channels * (g.ssm_d_conv - 1);
        const auto align = [](uint64_t bytes) { return (bytes + 255) & ~255ull; };
        plan.sequence_bytes = align((g.n_layers - qsa) * (recurrent + conv) * sizeof(float)) +
                              align(kernels::NG_HIST * kernels::NG_HC_DIM * sizeof(float)) +
                              align(core::qsa_state_bytes(g, config.context_cells)) +
                              (qsa - 1) * align(core::qsa_state_bytes(g, config.context_cells, false));
        uint64_t bytes = plan.sequence_bytes;
        plan.slot_bytes.reserve(ranked.size());
        for (const auto& pair : ranked) {
            const auto slot = static_cast<int64_t>(layout.blob_bytes(pair.first));
            bytes += core::ExpertCache::slot_stride(slot);
            plan.slot_bytes.push_back(slot);
        }
        size_t free = 0, total = 0;
        check(hipMemGetInfo(&free, &total), "read device memory budget");
        if (bytes > free || config.reserve_bytes > free - bytes)
            throw std::runtime_error("device memory cannot hold full expert residency, INT8 sequence storage and reserve");
        return plan;
    }
};

void validate_expert_order(const core::ModelGeometry& g, const std::vector<std::pair<int32_t, int32_t>>& ranked) {
    const auto count = static_cast<size_t>(g.n_layers * g.n_expert);
    if (ranked.size() != count) throw std::runtime_error("expert profile must rank every expert");
    std::vector<bool> seen(count);
    for (const auto& [layer, expert] : ranked) {
        const auto i = static_cast<size_t>(layer * g.n_expert + expert);
        if (seen[i]) throw std::runtime_error("expert profile repeats an expert");
        seen[i] = true;
    }
}

}  // namespace

struct InferenceEngine::Model {
    core::ModelGeometry geometry;
    std::unique_ptr<core::DeviceArena> canonical;
    core::WeightTable weights;
    core::NativeDense dense;
    core::NativeEmbed embed;
    core::NativeHead head;
    kernels::PleTable ple;
};

struct InferenceEngine::ExpertMemory {
    core::ArenaExpertSource source;
    core::ExpertCache cache;

    bool transfer_pending = false;

    // ExpertCache queues fills on the default stream. Keep their host source
    // live if assembly fails before the startup copy fence.
    ~ExpertMemory() {
        if (transfer_pending) (void) hipStreamSynchronize(nullptr);
    }
};

struct InferenceEngine::ExecutionContext {
    hipStream_t stream = nullptr;
    std::unique_ptr<core::DeviceArena> activations;

    ~ExecutionContext() {
        if (stream) {
            (void) hipStreamSynchronize(stream);
            (void) hipStreamDestroy(stream);
        }
    }

    void check_embedding(const Model& model) {
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "open compute stream");
        const size_t elements = model.geometry.n_embd;
        activations = std::make_unique<core::DeviceArena>(elements * sizeof(float));
        auto* row = static_cast<float*>(activations->base());
        std::vector<float> host(elements);
        model.embed.gather_one(0, row, stream);
        check(hipMemcpyAsync(host.data(), row, elements * sizeof(float), hipMemcpyDeviceToHost, stream),
              "read the first embedding row");
        check(hipStreamSynchronize(stream), "check the first embedding row");
        bool nonzero = false;
        for (const auto value : host) {
            if (!std::isfinite(value)) throw std::runtime_error("embedding row is not finite");
            nonzero |= value != 0;
        }
        if (!nonzero) throw std::runtime_error("embedding row is empty");
    }
};

InferenceEngine::InferenceEngine() = default;
InferenceEngine::~InferenceEngine() = default;
const LoadInfo& InferenceEngine::load_info() const { return info_; }

std::unique_ptr<InferenceEngine> EngineBuilder::build(const EngineConfig& config) {
    if (config.context_cells < 2 || config.context_cells > 65536)
        throw std::runtime_error("resident context capacity must be between 2 and 65536 cells");
    check(hipSetDevice(0), "select the Workstation GPU");
    hipDeviceProp_t device{};
    check(hipGetDeviceProperties(&device, 0), "read Workstation GPU properties");
    const std::string arch = device.gcnArchName;
    if (arch.substr(0, arch.find(':')) != "gfx906" || device.warpSize != 64)
        throw std::runtime_error("this engine requires a gfx906 GPU with wave64");

    auto engine = std::unique_ptr<InferenceEngine>(new InferenceEngine);
    auto& model = *(engine->model_ = std::make_unique<InferenceEngine::Model>());
    auto& g = model.geometry;
    const auto shards = gguf_split_paths(config.model);
    std::string err;
    {
        const GgufFile meta(shards.front());
        int64_t top_k;
        if (!core::geometry_from_gguf(meta, g, top_k, err)) throw std::runtime_error(err);
        if (!(err = core::compiled_geometry_mismatch(g)).empty()) throw std::runtime_error(err);
    }
    if (!kernels::cpu::expert_layout_load(config.pack, g.n_layers, g.n_expert, err)) throw std::runtime_error(err);
    const auto& layout = kernels::cpu::expert_layout();
    if (!layout.native || layout.fmt.size() != static_cast<size_t>(g.n_layers))
        throw std::runtime_error("a native Qwen4 expert pack is required");
    for (const auto& f : layout.fmt)
        if (!kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff))
            throw std::runtime_error("expert pack contains a format that the GPU cannot run");

    std::set<std::string> skip;
    if (!core::NativeDense::served_names(shards, true, skip, err) ||
        !core::NativeDense::keep_unquantized_ple_key(config.pack, skip, err))
        throw std::runtime_error(err);
    skip.insert("output.weight");
    skip.insert("token_embd.weight");
    uint64_t canonical_bytes;
    if (!core::WeightTable::pool_bytes(config.pack, canonical_bytes, err, &skip)) throw std::runtime_error(err);
    model.canonical = std::make_unique<core::DeviceArena>(canonical_bytes);
    if (!model.weights.load(config.pack, model.canonical->base(), canonical_bytes, err, &skip) ||
        !model.dense.load(shards, model.weights, err, true) || !model.weights.bind_qwen4(g, err))
        throw std::runtime_error(err);
    const auto* output = model.weights.find("output.weight");
    if (!output || output->ne0 != g.n_embd || output->ne1 != g.n_vocab)
        throw std::runtime_error("output weight does not match model geometry");
    if (!model.embed.load(shards, g.n_embd, g.n_vocab, err) || !model.head.load(shards, g.n_embd, g.n_vocab, err))
        throw std::runtime_error(err);
    kernels::PleIoOptions ple_io;
    ple_io.mode = kernels::PleIo::Mmap;
    ple_io.lock = true;
    if (!model.ple.open(config.ple, err, ple_io)) throw std::runtime_error(err);
    if (std::string_view(model.ple.format()) != "BF16") throw std::runtime_error("the PLE table must use BF16");

    auto& execution = *(engine->execution_ = std::make_unique<InferenceEngine::ExecutionContext>());
    execution.check_embedding(model);

    std::vector<std::pair<int32_t, int32_t>> ranked;
    int64_t profile_slots;
    if (!core::read_expert_profile(config.expert_profile, g.n_layers, g.n_expert, ranked, profile_slots, err))
        throw std::runtime_error(err);
    validate_expert_order(g, ranked);
    core::qsa_set_kv_int8(true);
    const auto plan = MemoryPlanner::plan(g, config, layout, ranked);
    auto& experts = *(engine->experts_ = std::make_unique<InferenceEngine::ExpertMemory>());
    experts.source.set_gguf(config.model);
    if (!experts.source.open(config.pack, g.n_layers, g.n_expert, 0, err) ||
        !experts.cache.open_sized(plan.slot_bytes, g.n_layers, g.n_expert, err))
        throw std::runtime_error(err);
    experts.transfer_pending = true;
    for (size_t i = 0; i < ranked.size(); ++i) {
        const auto [layer, expert] = ranked[i];
        const auto slot = experts.cache.admit(layer, expert);
        const auto* blob = experts.source.blob_at(layer, expert);
        if (slot == core::kNotResident || !blob) throw std::runtime_error("cannot bind an expert to its device slot");
        if (!experts.cache.fill_slot_queued(slot, blob, err, plan.slot_bytes[i])) throw std::runtime_error(err);
    }
    if (!experts.cache.sync_queued(err)) throw std::runtime_error(err);
    experts.transfer_pending = false;
    const auto [layer, expert] = ranked.front();
    if (!experts.cache.verify_slot(experts.cache.slot_of(layer, expert), experts.source.blob_at(layer, expert),
                                   err, plan.slot_bytes.front()))
        throw std::runtime_error(err);

    engine->info_ = {device.name, g.n_layers, canonical_bytes + model.dense.allocated_bytes() + model.head.weight_bytes(),
                     model.ple.rows(), plan.sequence_bytes, config.context_cells, experts.cache.resident(),
                     g.n_layers * g.n_expert};
    return engine;
}

}  // namespace strata::runtime
