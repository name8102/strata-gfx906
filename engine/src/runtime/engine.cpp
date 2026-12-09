#include "strata/runtime/engine.hpp"

#include "dflash2.hpp"

#include "strata/core/device.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/executor/prefill/chunk_major.hpp"
#include "strata/executor/window/executor.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/model/qwen4/chunk_ple.hpp"
#include "strata/model/qwen4/model_view.hpp"
#include "strata/state/resident_sequence.hpp"
#include "strata/spec/window_rule.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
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
        plan.sequence_bytes = state::ResidentSequenceLayout(g, config.context_cells).bytes();
        uint64_t bytes = plan.sequence_bytes + state::RopeTables::bytes(g.n_rot, config.context_cells);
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
    kernels::PleConsts ple_constants = kernels::ple_artifact_consts();
    kernels::RopeScaling rope;
    kernels::PleWeights ple_weights;
    model::qwen4::HeadWeights head_weights{};
    std::vector<int32_t> stop_ids;

    model::qwen4::ModelView view() {
        return {geometry, weights, embed, head, ple, ple_constants, rope, ple_weights, head_weights};
    }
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
    ExecutionContext() { check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "open compute stream"); }

    ~ExecutionContext() {
        if (stream) {
            (void) hipStreamSynchronize(stream);
            (void) hipStreamDestroy(stream);
        }
    }

};

InferenceEngine::InferenceEngine() = default;
InferenceEngine::~InferenceEngine() = default;
const LoadInfo& InferenceEngine::load_info() const { return info_; }

void InferenceEngine::start_sequence(std::span<const int32_t> tokens) {
    auto& m = *model_;
    if (tokens.empty() || tokens.size() > static_cast<size_t>(info_.context_cells))
        throw std::invalid_argument("prompt does not fit resident sequence capacity");
    if (std::any_of(tokens.begin(), tokens.end(), [&](int32_t token) { return token < 0 || token >= m.geometry.n_vocab; }))
        throw std::invalid_argument("token is outside the vocabulary");
    window_.reset();
    sequence_.reset();
    const auto capacity = info_.context_cells;
    if (!rope_) rope_ = std::make_unique<state::RopeTables>(m.geometry.n_rot, capacity, m.rope);
    sequence_ = std::make_unique<state::ResidentSequence>(state::ResidentSequenceLayout(m.geometry, capacity), execution_->stream);
}

std::vector<float> InferenceEngine::prefill(std::span<const int32_t> tokens) {
    start_sequence(tokens);
    try {
        return executor::run_chunk_major(tokens, model_->view(), *sequence_, experts_->source, experts_->cache, execution_->stream);
    } catch (...) {
        sequence_.reset();
        throw;
    }
}

Generation InferenceEngine::generate(std::span<const int32_t> prompt, int max_new, int max_width, double draft_confidence) {
    if (max_new < 1 || max_width < 1 || max_width > max_window || !std::isfinite(draft_confidence) ||
        draft_confidence < 0 || draft_confidence > 1 || prompt.size() + max_new > static_cast<size_t>(info_.context_cells))
        throw std::invalid_argument("invalid generation limits or sequence exceeds resident capacity");
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](auto start) { return std::chrono::duration<double>(Clock::now()-start).count(); };
    Generation result;
    result.tokens.reserve(max_new);
    auto* draft = max_width > 1 ? drafter_.get() : nullptr;
    if (draft) draft->reset(max_width);
    try {
        const auto prompt_start = Clock::now();
        start_sequence(prompt);
        const auto stream = execution_->stream;
        const auto view = model_->view();
        const int64_t last = prompt.size()-1;
        // The final prompt token goes through the same Window as decode, so
        // the first draft has both its committed tap and the target's pick.
        if (last > 0) {
            const auto count = draft ? std::min<int64_t>(last, Dflash2Decoder::prefill_rows) : 0;
            const auto first = last-count;
            std::unique_ptr<core::DeviceArena> taps;
            auto target = model::qwen4::TargetTaps{};
            if (count) {
                const auto taps_per_row = draft->window_taps().layers.size()*view.geometry.n_embd;
                taps = std::make_unique<core::DeviceArena>(count*taps_per_row*sizeof(float));
                target = draft->taps(static_cast<float*>(taps->base()));
            }
            executor::run_chunk_major(prompt.first(last), view, *sequence_, experts_->source, experts_->cache, stream,
                                      target, first, false);
            if (count) draft->context(target.rows, count, first);
        }
        window_ = std::make_unique<executor::WindowExecutor>(view, *sequence_, experts_->cache, stream, graph_, true,
                                    draft ? draft->window_taps() : model::qwen4::TargetTaps{});
        auto& target = *window_;
        int32_t anchor = target.pick(prompt.last(1), true).front();
        result.prefill_seconds = seconds(prompt_start);
        const auto decode_start = Clock::now();
        int keep = 1;
        int64_t first = last;
        std::array<int32_t, max_window> rows;
        const auto& stop_ids = model_->stop_ids;
        const auto stop = [&](int32_t id) { return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end(); };
        while (static_cast<int>(result.tokens.size()) < max_new) {
            rows[0] = anchor;
            const auto cap = std::min(max_width, max_new-static_cast<int>(result.tokens.size()));
            const int width = draft && !stop(anchor) ? draft->propose(rows.data(), cap, keep, first, draft_confidence) : 1;
            first = sequence_->committed();
            const auto proposed = std::span(rows).first(width);
            const auto picks = target.pick(proposed, width == 1);
            keep = spec::matching_prefix(rows.data(), picks.data(), width);
            const auto end = std::find_if(proposed.begin(), proposed.begin()+keep, stop);
            const bool stopped = end != proposed.begin()+keep;
            if (stopped) keep = end-proposed.begin()+1;
            if (width > 1) target.commit(keep);
            result.proposed += width-1;
            result.accepted += keep-1;
            ++result.windows;
            result.tokens.insert(result.tokens.end(), rows.begin(), rows.begin()+keep);
            if (stopped) break;
            anchor = picks[keep-1];
        }
        result.decode_seconds = seconds(decode_start);
        // The next explicit prefill/generation will bind a new sequence.
        window_.reset();
        return result;
    } catch (...) {
        window_.reset();
        sequence_.reset();
        throw;
    }
}

executor::WindowExecutor& InferenceEngine::window() {
    if (!sequence_) throw std::logic_error("start the sequence with Prefill before decoding");
    if (!window_)
        window_ = std::make_unique<executor::WindowExecutor>(model_->view(), *sequence_, experts_->cache, execution_->stream, graph_);
    return *window_;
}

std::span<const float> InferenceEngine::decode(int32_t token) {
    try {
        return window().append(token);
    } catch (...) {
        // A failed in-place Window may have advanced only some layers.
        window_.reset();
        sequence_.reset();
        throw;
    }
}

std::span<const float> InferenceEngine::verify(std::span<const int32_t> tokens) {
    return window().verify(tokens);
}

void InferenceEngine::commit(int accepted) {
    try {
        window().commit(accepted);
    } catch (...) {
        window_.reset();
        sequence_.reset();
        throw;
    }
}

uint64_t InferenceEngine::state_fingerprint() const {
    if (!sequence_) throw std::logic_error("no sequence to inspect");
    const auto& seq = *sequence_;
    const auto& g = model_->geometry;
    const auto s = core::qsa_shapes(g);
    const auto pos = seq.committed();
    uint64_t hash = 14695981039346656037ull;
    const auto mix = [&](std::span<const uint8_t> bytes) {
        for (auto byte : bytes) hash = (hash ^ byte) * 1099511628211ull;
    };
    std::vector<uint8_t> host;
    const auto device = [&](const void* data, size_t bytes) {
        if (!bytes) return;
        host.resize(bytes);
        check(hipMemcpy(host.data(), data, bytes, hipMemcpyDeviceToHost), "read effective sequence state");
        mix(host);
    };
    mix({reinterpret_cast<const uint8_t*>(&pos), sizeof(pos)});
    mix({reinterpret_cast<const uint8_t*>(seq.ple_previous()), 2*sizeof(int32_t)});
    mix({reinterpret_cast<const uint8_t*>(seq.tokens().data()), seq.tokens().size_bytes()});
    device(seq.ple_history(), kernels::NG_HIST*kernels::NG_HC_DIM*sizeof(float));
    for (int64_t l = 0; l < g.n_gdn_layers(); ++l) {
        device(seq.gdn(l), g.ssm_state_size*g.ssm_state_size*g.ssm_v_heads*sizeof(float));
        device(seq.convolution(l), g.ssm_conv_channels*(g.ssm_d_conv-1)*sizeof(float));
    }
    const auto full = pos / s.page_size;
    const auto rem = pos % s.page_size;
    for (int64_t l = 0; l < g.n_qsa_layers(); ++l) {
        const auto st = seq.qsa(l);
        const auto kv = [&](const auto* base, int64_t cols) {
            const auto stride = s.page_size * cols;
            device(base, full*s.n_head_kv*stride*sizeof(*base));
            if (rem) for (int64_t h = 0; h < s.n_head_kv; ++h)
                device(base+(full*s.n_head_kv+h)*stride, rem*cols*sizeof(*base));
        };
        kv(st.k, s.head_dim);
        kv(st.v, s.head_dim);
        kv(st.k_scale, s.head_dim/kernels::KV_Q8_GROUP);
        kv(st.v_scale, s.head_dim/kernels::KV_Q8_GROUP);
        device(st.index_tail, (pos%s.idx_block)*s.idx_dim*sizeof(float));
        device(st.index_dead, s.idx_dim*sizeof(float));
        device(st.index_pooled, (pos/s.idx_block)*s.idx_dim*sizeof(float));
        device(st.index_position, sizeof(int32_t));
    }
    return hash;
}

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
    engine->graph_ = config.graph;
    auto& model = *(engine->model_ = std::make_unique<InferenceEngine::Model>());
    auto& g = model.geometry;
    const auto shards = gguf_split_paths(config.model);
    std::string err;
    {
        const GgufFile meta(shards.front());
        int64_t top_k;
        if (!core::geometry_from_gguf(meta, g, top_k, err)) throw std::runtime_error(err);
        if (!(err = core::compiled_geometry_mismatch(g)).empty()) throw std::runtime_error(err);
        for (const auto* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"})
            if (const auto* v = meta.get(key); v && v->u < static_cast<uint64_t>(g.n_vocab)) model.stop_ids.push_back(v->u);
        const auto prefix = std::string(model_family_arch(g.family));
        if (const auto* v = meta.get(prefix + ".rope.freq_base"); v && v->num() > 1) model.rope.freq_base = v->num();
        if (const auto* v = meta.get(prefix + ".rope.scaling.type"); v && v->s != "none")
            throw std::runtime_error("the resident Prefill path requires an unscaled RoPE model");
        const auto array = [&](const char* key) {
            std::vector<uint64_t> out;
            if (const auto* v = meta.get(prefix + key); v && v->type == MetaType::ARRAY)
                for (const auto& e : v->items) out.push_back(e.u);
            return out;
        };
        const auto mult = array(".ple.layer_multipliers"), vocab = array(".ple.head_vocab_sizes"), offsets = array(".ple.head_offsets");
        if ((!mult.empty() || !vocab.empty() || !offsets.empty()) &&
            !kernels::ple_consts_from_arrays(mult, vocab, offsets, 0, model.ple_constants, err)) throw std::runtime_error(err);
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
    model.ple_weights = model::qwen4::bind_ple(model.weights);
    model.head_weights = model::qwen4::bind_head(model.weights);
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

    engine->execution_ = std::make_unique<InferenceEngine::ExecutionContext>();

    if (!config.draft_model.empty())
        engine->drafter_ = std::make_unique<Dflash2Decoder>(config.draft_model, model.view(), config.draft_block_input);

    std::vector<std::pair<int32_t, int32_t>> ranked;
    int64_t profile_slots;
    if (!core::read_expert_profile(config.expert_profile, g.n_layers, g.n_expert, ranked, profile_slots, err))
        throw std::runtime_error(err);
    validate_expert_order(g, ranked);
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
