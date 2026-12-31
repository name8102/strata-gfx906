#include "strata/runtime/engine.hpp"

#include "conversations.hpp"
#include "dflash2.hpp"

#include "strata/backend/hip/rocblas_gemm.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/device.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/executor/prefill/chunk_major.hpp"
#include "strata/executor/prefill/chunk_experts.hpp"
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

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <coroutine>
#include <utility>
#include <cstdio>
#include <cstdlib>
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
    state::ResidentSequenceLayout sequence;
    std::vector<int64_t> slot_bytes;
};

class MemoryPlanner {
public:
    static MemoryPlan plan(const core::ModelGeometry& g, const EngineConfig& config,
                           const kernels::cpu::ExpertLayout& layout,
                           const std::vector<std::pair<int32_t, int32_t>>& ranked) {
        MemoryPlan plan{state::ResidentSequenceLayout(g, config.context_cells, config.resident_kv_cells), {}};
        const auto s = core::qsa_shapes(g);
        const auto selection = kernels::qsa_selection_width(config.context_cells, s);
        if (plan.sequence.streamed() && plan.sequence.resident_cells() / s.page_size <
                InferenceEngine::max_window * (selection / s.page_size + 2))
            throw std::invalid_argument("resident KV must fit the union of eight QSA selections");
        uint64_t expert_bytes = 0;
        plan.slot_bytes.reserve(ranked.size());
        for (const auto& pair : ranked) {
            const auto slot = static_cast<int64_t>(layout.blob_bytes(pair.first));
            expert_bytes += core::ExpertCache::slot_stride(slot);
            plan.slot_bytes.push_back(slot);
        }
        if (executor::max_chunk_loan_bytes(g, config.context_cells, plan.sequence.streamed()) > expert_bytes)
            throw std::runtime_error("Prefill workspace does not fit the expert arena loan");
        const auto known_workspace = 2 * executor::WindowExecutor::workspace_bytes(g, config.context_cells, ranked.size()) +
                                     executor::ChunkExperts::staging_bytes(layout);
        const auto bytes = expert_bytes + plan.sequence.bytes() + std::max(config.reserve_bytes, known_workspace);
        size_t free = 0, total = 0;
        check(hipMemGetInfo(&free, &total), "read device memory budget");
        if (bytes > free)
            throw std::runtime_error("device memory cannot hold full expert residency, INT8 sequence storage and execution workspace");
        return plan;
    }
};

}  // namespace

struct InferenceEngine::HostModel {
    core::ModelGeometry geometry;
    kernels::PleTable ple;
    kernels::PleConsts ple_constants = kernels::ple_artifact_consts();
    kernels::RopeScaling rope;
    std::vector<int32_t> stop_ids;
    std::vector<ops::BoundExpertWeights> expert_weights;
    std::vector<std::pair<int32_t, int32_t>> ranked;
    std::unique_ptr<core::PinnedArena> canonical;
    core::WeightTable weights;
    core::NativeDense::Prepared dense;
    core::NativeHead::Prepared head;
    core::NativeEmbed::Prepared embed;
    core::ArenaExpertSource experts;
    Dflash2Decoder::Prepared draft;
    backend::hip::GemmTuning tuning;
    std::unique_ptr<ConversationStore> conversations;
};

struct InferenceEngine::Model {
    explicit Model(HostModel& source) : host(source), geometry(source.geometry) {}
    HostModel& host;
    const core::ModelGeometry& geometry;
    std::unique_ptr<core::DeviceArena> canonical;
    core::WeightTable weights;
    core::NativeDense dense;
    core::NativeEmbed embed;
    core::NativeHead head;
    kernels::PleWeights ple_weights;
    model::qwen4::HeadWeights head_weights{};
    DiagnosticsConfig diagnostics;

    model::qwen4::ModelView view() {
        return {geometry, weights, embed, head, host.ple, host.ple_constants, host.rope, ple_weights, head_weights, host.expert_weights,
                diagnostics.trace_operators, diagnostics.qsa_fixture, diagnostics.qsa_fixture_layer,
                diagnostics.qsa_fixture_last, diagnostics.moe_fixture, diagnostics.moe_fixture_layer};
    }
};

struct InferenceEngine::ExpertMemory {
    explicit ExpertMemory(core::ArenaExpertSource& backing) : source(backing) {}
    core::ArenaExpertSource& source;
    core::ExpertCache cache;

    bool transfer_pending = false;

    // ExpertCache queues fills on the default stream. Keep their host source
    // live if assembly fails before the startup copy fence.
    ~ExpertMemory() {
        if (transfer_pending) (void) hipStreamSynchronize(nullptr);
        std::string err;
        if (!source.unpin(err)) std::fprintf(stderr, "%s\n", err.c_str());
    }
};

struct InferenceEngine::ExecutionContext {
    backend::hip::GemmConfig gemm_config;
    hipStream_t stream = nullptr;
    backend::hip::GemmBinding* gemm = nullptr;
    ExecutionContext() { check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "open compute stream"); }

    ~ExecutionContext() {
        (void) hipStreamSynchronize(stream);
        backend::hip::destroy_gemm(gemm);
        (void) hipStreamDestroy(stream);
    }
};

InferenceEngine::InferenceEngine() = default;
InferenceEngine::~InferenceEngine() {
    if (conversations_) conversations_->set_draft(nullptr);
}
const LoadInfo& InferenceEngine::load_info() const { return info_; }

void InferenceEngine::validate_prompt(std::span<const int32_t> tokens) const {
    if (tokens.empty() || tokens.size() > static_cast<size_t>(info_.context_cells))
        throw std::invalid_argument("prompt does not fit logical sequence capacity");
    if (std::any_of(tokens.begin(), tokens.end(), [&](int32_t token) { return token < 0 || token >= model_->geometry.n_vocab; }))
        throw std::invalid_argument("token is outside the vocabulary");
}

std::vector<model::qwen4::ImageGrid> InferenceEngine::validate_images(std::span<const int32_t> prompt,
        std::span<const model::qwen4::ImageInput> images) const {
    std::vector<model::qwen4::ImageGrid> grids;
    int64_t end = 0;
    for (const auto& image : images) {
        const auto& g = image.grid;
        if (g.start < end || g.width < 1 || g.height < 1 || g.end() >= static_cast<int64_t>(prompt.size()) ||
            image.embeddings.size() != static_cast<uint64_t>((g.end()-g.start)*model_->geometry.n_embd) ||
            !std::all_of(prompt.begin()+g.start, prompt.begin()+g.end(), [](int32_t id) { return id == model::qwen4::image_pad; }))
            throw std::invalid_argument("image embeddings must match a Qwen4 image token run followed by text");
        end = g.end();
        grids.push_back(g);
    }
    return grids;
}

void InferenceEngine::bind_image_positions() {
    active_positions_ = nullptr;
    if (conversations_->images.empty()) return;
    if (!image_positions_) image_positions_ = std::make_unique<model::qwen4::ImagePositions>(sequence_->capacity());
    active_positions_ = image_positions_->upload(conversations_->images, execution_->stream);
}

void InferenceEngine::require_committed_window() const {
    if ((window_ && window_->pending()) || (greedy_window_ && greedy_window_->pending()))
        throw std::logic_error("commit or reject the pending Window first");
}

void InferenceEngine::bind_sequence() {
    if (!sequence_) sequence_ = std::make_unique<state::ResidentSequence>(*sequence_layout_, execution_->stream);
}

void InferenceEngine::discard_sequence() {
    conversations_->invalidate_live_reuse();
    active_positions_ = nullptr;
    if (drafter_) drafter_->clear_context();
    window_.reset();
    greedy_window_.reset();
    (void) hipStreamSynchronize(execution_->stream);
    sequence_.reset();
}

int64_t InferenceEngine::committed() const { return sequence_ ? sequence_->committed() : 0; }

void InferenceEngine::start_sequence(std::span<const int32_t> tokens) {
    validate_prompt(tokens);
    require_committed_window();
    conversations_->invalidate_live_reuse();
    active_positions_ = nullptr;
    if (sequence_) sequence_->clear(execution_->stream);
    else bind_sequence();
    if (drafter_) drafter_->clear_context();
}

std::vector<float> InferenceEngine::append_prompt(std::span<const int32_t> tokens,
        std::span<const model::qwen4::ImageInput> images) {
    if (tokens.empty()) return {};
    const model::qwen4::RotaryBinding positions(active_positions_);
    const auto start = sequence_->committed();
    const bool has_image_rows = !images.empty() && images.back().grid.end() > start;
    // Small extensions do not need a workspace loan or a DMA of the prefix
    // into prompt staging. Let the resident Window fetch only its selections.
    if (tokens.size() <= 64 && !has_image_rows) {
        std::span<const float> logits;
        while (!tokens.empty()) {
            const auto rows = tokens.first(std::min<size_t>(max_window, tokens.size()));
            if (rows.size() == 1) logits = window().append(rows.front());
            else {
                logits = window().verify(rows);
                window().commit(rows.size());
            }
            tokens = tokens.subspan(rows.size());
        }
        const auto last = logits.last(model_->geometry.n_vocab);
        return {last.begin(), last.end()};
    }
    return executor::run_chunk_major(tokens, model_->view(), *sequence_, experts_->source, experts_->cache,
                                     execution_->stream, execution_->gemm, diagnostics_.kv_stats, {}, 0, true, {}, images);
}

std::vector<float> InferenceEngine::prefill(std::span<const int32_t> tokens) {
    start_sequence(tokens);
    try {
        auto logits = append_prompt(tokens);
        conversations_->next_logits = logits;
        return logits;
    } catch (...) {
        discard_sequence();
        throw;
    }
}

std::vector<float> InferenceEngine::prefill_reusing(const std::vector<int32_t>& tokens, int64_t& reused,
        std::span<const model::qwen4::ImageInput> images) {
    validate_prompt(tokens);
    auto grids = validate_images(tokens, images);
    require_committed_window();
    bind_sequence();
    try {
        if (!conversations_->select(*sequence_, model_->geometry, tokens, grids, /*require_prediction=*/false)) {
            if (sequence_->committed()) sequence_->clear(execution_->stream);
            if (drafter_) drafter_->clear_context();
        }
        reused = sequence_->committed();
        conversations_->images = std::move(grids);
        bind_image_positions();
        if (reused == static_cast<int64_t>(tokens.size())) return {};
        auto logits = append_prompt(std::span(tokens).subspan(reused), images);
        conversations_->next_logits = logits;
        return logits;
    } catch (...) {
        discard_sequence();
        throw;
    }
}

size_t InferenceEngine::save_session(const std::string& path) {
    require_committed_window();
    if (!committed()) throw std::logic_error("no committed sequence to save");
    return conversations_->save(path, *sequence_, model_->geometry);
}

size_t InferenceEngine::restore_session(const std::string& path) {
    require_committed_window();
    bind_sequence();
    try {
        const auto bytes = conversations_->restore(path, *sequence_, model_->geometry);
        bind_image_positions();
        return bytes;
    } catch (...) {
        discard_sequence();
        throw;
    }
}

void InferenceEngine::prepare_generation(int max_width) {
    if (max_width < 1 || max_width > max_window) throw std::invalid_argument("invalid generation window width");
    bind_sequence();
    generation_window();
    if (max_width > 1 && drafter_) drafter_->prepare(max_width);
}

struct InferenceEngine::GenerationWork {
    using Item = executor::WindowExecutor::BatchItem;
    struct promise_type;
    struct Window {
        Item item;
        std::exception_ptr failure;
        bool decode = false;
        bool await_ready() const noexcept { return false; }
        void await_suspend(std::coroutine_handle<promise_type>);
        kernels::VerifiedPrefix await_resume() const {
            if (failure) std::rethrow_exception(failure);
            return item.result;
        }
        void run() {
            try {
                const model::qwen4::RotaryBinding binding(item.rotary_positions);
                if (item.prompt) {
                    item.executor->append_known(item.tokens);
                    item.result = {static_cast<int32_t>(item.tokens.size()), -1};
                } else {
                    item.result = item.executor->verify_and_commit(item.tokens, item.sampling, item.history, item.stop_rows);
                }
            } catch (...) { failure = std::current_exception(); }
        }
    };
    struct Prefill {
        executor::PrefillItem item;
        std::exception_ptr failure;
        bool await_ready() const noexcept { return false; }
        void await_suspend(std::coroutine_handle<promise_type>);
        void await_resume() const { if (failure) std::rethrow_exception(failure); }
    };
    struct promise_type {
        Window* window = nullptr;
        Prefill* prefill = nullptr;
        Generation result;
        std::exception_ptr failure;
        GenerationWork get_return_object() { return GenerationWork(std::coroutine_handle<promise_type>::from_promise(*this)); }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_value(Generation value) { result = std::move(value); }
        void unhandled_exception() { failure = std::current_exception(); }
    };
    explicit GenerationWork(std::coroutine_handle<promise_type> handle) : handle(handle) {}
    GenerationWork(GenerationWork&& other) noexcept : handle(std::exchange(other.handle, {})) {}
    ~GenerationWork() { if (handle) handle.destroy(); }
    bool done() const { return handle.done(); }
    void resume() { handle.promise().window = nullptr; handle.promise().prefill = nullptr; handle.resume(); }
    promise_type& state() const { return handle.promise(); }
    std::coroutine_handle<promise_type> handle;
};

void InferenceEngine::GenerationWork::Window::await_suspend(std::coroutine_handle<promise_type> handle) {
    handle.promise().window = this;
}

void InferenceEngine::GenerationWork::Prefill::await_suspend(std::coroutine_handle<promise_type> handle) {
    handle.promise().prefill = this;
}

Generation InferenceEngine::generate(std::span<const int32_t> prompt, int max_new, int max_width, std::optional<double> draft_confidence,
                                     bool reuse_prefix, const GenerationEvents& events,
                                     const kernels::SamplerParams* sampling, int64_t turn_prefix,
                                     std::span<const model::qwen4::ImageInput> images, int64_t shared_prefix) {
    auto work = generate_steps(prompt, max_new, max_width, draft_confidence, reuse_prefix, events, sampling,
                               turn_prefix, images, shared_prefix);
    while (!work.done()) {
        work.resume();
        if (auto* window = work.state().window) window->run();
        if (auto* prefill = work.state().prefill) {
            try {
                executor::run_prefill_batch(std::span(&prefill->item, 1), model_->view(), experts_->source, experts_->cache,
                                            execution_->stream, execution_->gemm, diagnostics_.kv_stats);
            } catch (...) { prefill->failure = std::current_exception(); }
        }
    }
    if (work.state().failure) std::rethrow_exception(work.state().failure);
    return std::move(work.state().result);
}

InferenceEngine::GenerationWork InferenceEngine::generate_steps(std::span<const int32_t> prompt, int max_new, int max_width,
                                     std::optional<double> draft_confidence, bool reuse_prefix, const GenerationEvents& events,
                                     const kernels::SamplerParams* sampling, int64_t turn_prefix,
                                     std::span<const model::qwen4::ImageInput> images, int64_t shared_prefix) {
    if (max_new < 1 || max_width < 1 || max_width > max_window ||
        (draft_confidence && !(*draft_confidence >= 0 && *draft_confidence <= 1)) ||
        prompt.size() + max_new > static_cast<size_t>(info_.context_cells))
        throw std::invalid_argument("invalid generation limits or sequence exceeds resident capacity");
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](auto start) { return std::chrono::duration<double>(Clock::now()-start).count(); };
    Generation result;
    result.tokens.reserve(max_new);
    auto* draft = max_width > 1 ? drafter_.get() : nullptr;
    const auto cancelled = [&] { return events.cancelled && events.cancelled(); };
    const auto budget = [&] { return events.window_budget ? std::clamp(events.window_budget(), 1, max_window) : max_window; };
    validate_prompt(prompt);
    auto grids = validate_images(prompt, images);
    require_committed_window();
    try {
        const auto prompt_start = Clock::now();
        if (reuse_prefix) {
            bind_sequence();
            const std::vector<int32_t> ids(prompt.begin(), prompt.end());
            if (conversations_->select(*sequence_, model_->geometry, ids, grids)) result.reused = sequence_->committed();
            else start_sequence(prompt);
        } else start_sequence(prompt);
        auto& prediction = conversations_->next_logits;
        if (result.reused == static_cast<int64_t>(prompt.size()) && prediction.empty()) {
            // A snapshot made by the fixed-token tools may not contain a prediction.
            start_sequence(prompt);
            result.reused = 0;
        }
        conversations_->images = std::move(grids);
        bind_image_positions();
        if (events.resumed) events.resumed(result.reused);
        auto progress = [&](int64_t position) {
            result.prompt_read = position - result.reused;
            if (events.prompt_progress) events.prompt_progress(position);
            return cancelled();
        };
        const auto cancel_prefill = [&] {
            result.finish = Generation::Finish::cancelled;
            result.prefill_seconds = seconds(prompt_start);
            if (sequence_->committed() > result.reused) prediction.clear();
            return result;
        };
        if (cancelled()) co_return cancel_prefill();
        if (draft) {
            if (!draft->has_context(result.reused)) draft->clear_context();
            draft->prepare(max_width);
        }
        const auto stream = execution_->stream;
        const auto view = model_->view();
        const int64_t last = prompt.size()-1;
        // Leave the final prompt token for the target's pick and the first
        // draft round. Short extensions use the same Window as decode.
        const bool exact = result.reused > last;
        if (!exact) prediction.clear();
        // The template can re-encode the assistant turn on a tool result or
        // edited retry. Capture the running state before its short header.
        const bool checkpoint = !exact && turn_prefix > 0 && turn_prefix >= result.reused && turn_prefix <= last &&
                                (images.empty() || images.back().grid.end() <= turn_prefix);
        const auto bulk_end = checkpoint ? turn_prefix : last;
        const auto inside_image = [&](int64_t position) {
            return std::any_of(images.begin(), images.end(), [&](const auto& image) {
                return image.grid.start < position && position < image.grid.end();
            });
        };
        if (!reuse_prefix || shared_prefix <= result.reused || shared_prefix >= bulk_end || inside_image(shared_prefix))
            shared_prefix = 0;
        const bool has_image_rows = !images.empty() && images.back().grid.end() > result.reused;
        if (bulk_end - result.reused > 64 || has_image_rows) {
            const auto count = draft ? std::min<int64_t>(bulk_end - result.reused, Dflash2Decoder::prefill_rows) : 0;
            const auto first = bulk_end-count;
            for (auto pos = sequence_->committed(); pos < bulk_end; pos = sequence_->committed()) {
                if (cancelled()) co_return cancel_prefill();
                const auto competing = [&] { return events.prefill_yield && events.prefill_yield(); };
                // Bound new work while other requests are runnable. If one arrives mid-run,
                // unwind at an existing chunk boundary after publishing KV and returning the loan.
                const bool scheduled = competing();
                const auto token_budget = events.prefill_budget ? std::clamp(events.prefill_budget(), 1, 8192) : 512;
                auto end = scheduled ? std::min(bulk_end, pos + token_budget) : bulk_end;
                if (scheduled && shared_prefix > pos) end = std::min(end, shared_prefix);
                {
                    const auto tap_pos = std::max(pos, first);
                    std::unique_ptr<core::DeviceArena> taps;
                    auto prefill_taps = model::qwen4::TargetTaps{};
                    if (tap_pos < end) {
                        const auto taps_per_row = draft->window_taps().layers.size()*view.geometry.n_embd;
                        taps = std::make_unique<core::DeviceArena>((end-tap_pos)*taps_per_row*sizeof(float));
                        prefill_taps = draft->taps(static_cast<float*>(taps->base()));
                    }
                    const auto chunk_progress = [&](int64_t position) {
                        if (progress(position)) return true;
                        constexpr int64_t checkpoint_interval = 32 * 1024;
                        if (position == shared_prefix || (reuse_prefix &&
                            position - conversations_->last_checkpoint() >= checkpoint_interval && !inside_image(position)))
                            conversations_->checkpoint(*sequence_, model_->geometry);
                        return position < end && competing();
                    };
                    if (scheduled) {
                        co_await GenerationWork::Prefill{{prompt.subspan(pos, end-pos), sequence_.get(), prefill_taps,
                                                          tap_pos, images, active_positions_}, {}};
                        chunk_progress(sequence_->committed());
                    } else {
                        const model::qwen4::RotaryBinding positions(active_positions_);
                        executor::run_chunk_major(prompt.subspan(pos, end-pos), view, *sequence_, experts_->source,
                                                  experts_->cache, stream, execution_->gemm, diagnostics_.kv_stats,
                                                  prefill_taps, tap_pos, false, chunk_progress, images, shared_prefix);
                    }
                    if (cancelled()) co_return cancel_prefill();
                    if (sequence_->committed() > tap_pos)
                        draft->context(prefill_taps.rows, sequence_->committed()-tap_pos, tap_pos);
                }
                if (!scheduled && sequence_->committed() < bulk_end && competing()) co_await std::suspend_always{};
            }
        }
        const int64_t boundaries[] = {shared_prefix && sequence_->committed() < shared_prefix ? shared_prefix : 0,
                                      checkpoint ? turn_prefix : 0, last};
        for (int boundary = 0; boundary < 3; ++boundary) {
            const auto end = boundaries[boundary];
            for (auto first = sequence_->committed(); first < end; first = sequence_->committed()) {
                auto& target = generation_window();
                // Pack whole short Prefill windows. Slicing each prompt by the number
                // of live requests repeats the sequence-local attention for tiny pieces.
                const auto rows = prompt.subspan(first, std::min<int64_t>(max_window, end-first));
                co_await GenerationWork::Window{{&target, rows, nullptr, {}, 0, true, active_positions_}, {}};
                if (draft) draft->context(generation_taps(), rows.size(), first);
                if (progress(sequence_->committed())) co_return cancel_prefill();
            }
            if (boundary < 2 && end) conversations_->checkpoint(*sequence_, model_->geometry);
        }
        const auto penalty_from = kernels::penalty_window_from(last, false);
        auto& target = generation_window();
        const auto sample = [&](int row, int64_t position, std::span<const int32_t> history,
                                std::span<const float> saved = {}) {
            auto params = sampling ? *sampling : kernels::SamplerParams{};
            if (!sampling) params.greedy = true;
            params.counter = position;
            return target.sample(row, params, history, saved);
        };
        int32_t anchor;
        int keep = 0;
        if (exact) anchor = sample(0, last, sequence_->tokens().subspan(penalty_from), prediction);
        else {
            keep = 1;
            anchor = (co_await GenerationWork::Window{{&target, prompt.last(1), sampling, {}, 0, false, active_positions_}, {}}).next;
            progress(sequence_->committed());
        }
        if (events.first_logits) {
            if (exact) events.first_logits(prediction);
            else events.first_logits(target.read_logits(0));
        }
        result.prefill_seconds = seconds(prompt_start);
        const auto decode_start = Clock::now();
        const bool timing = diagnostics_.decode_timing;
        // A shared drafter can switch lanes during co_await. Keep observations
        // with the request, including the probabilities for the pending window.
        spec::DraftWindow policy;
        // The cost table does not include sampling or repetition penalties.
        if (sampling && !draft_confidence) draft_confidence = 0.55;
        int64_t first = last;
        std::array<int32_t, max_window> rows;
        const auto& stop_ids = host_->stop_ids;
        const auto stop = [&](int32_t id) { return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end(); };
        while (static_cast<int>(result.tokens.size()) < max_new) {
            if (cancelled()) {
                result.finish = Generation::Finish::cancelled;
                break;
            }
            rows[0] = anchor;
            const auto cap = std::min({max_width, verify_width_cap_, budget(), max_new-static_cast<int>(result.tokens.size())});
            int width = 1;
            const auto draft_start = timing ? Clock::now() : Clock::time_point{};
            if (draft && keep) {
                if (cap > 1 && !stop(anchor)) width = draft->propose(rows.data(), cap, keep, first, policy, draft_confidence, generation_taps());
                else draft->context(generation_taps(), keep, first);
            }
            const auto verify_start = timing ? Clock::now() : Clock::time_point{};
            first = sequence_->committed();
            kernels::VerifiedPrefix verified;
            for (;;) {
                uint32_t stop_rows = 0;
                for (int t = 0; t < width; ++t) if (stop(rows[t])) stop_rows |= 1u << t;
                try {
                    verified = co_await GenerationWork::Window{{&target, std::span(rows).first(width), sampling,
                        sequence_->tokens().subspan(penalty_from), stop_rows, false, active_positions_}, {}, true};
                    break;
                } catch (const executor::WindowCaptureOutOfMemory& error) {
                    if (!draft || width == 1) throw;
                    verify_width_cap_ = --width;
                    std::fprintf(stderr, "DFlash2: Verify width capped at %d after graph capture: %s\n",
                                 width, error.what());
                }
            }
            keep = verified.kept;
            if (!draft_confidence && width > 1) policy.observe(width, keep);
            if (timing) {
                const auto elapsed_ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b-a).count(); };
                std::fprintf(stderr, "Decode window: pos=%lld width=%d proposed=%d accepted=%d committed=%d draft_ms=%.4f verify_commit_ms=%.4f\n",
                             static_cast<long long>(first), width, width-1, keep-1, keep, elapsed_ms(draft_start, verify_start),
                             elapsed_ms(verify_start, Clock::now()));
            }
            result.proposed += width-1;
            result.accepted += keep-1;
            ++result.windows;
            result.tokens.insert(result.tokens.end(), rows.begin(), rows.begin()+keep);
            if (events.token) for (const auto id : std::span(rows).first(keep)) events.token(id);
            if (stop(rows[keep-1])) {
                result.finish = Generation::Finish::stop;
                break;
            }
            anchor = verified.next;
        }
        if (keep) {
            if (draft) draft->context(generation_taps(), keep, first);
            prediction = target.read_logits(keep-1);
        }
        result.decode_seconds = seconds(decode_start);
        co_return result;
    } catch (...) {
        discard_sequence();
        throw;
    }
}

float* InferenceEngine::generation_taps() {
    if (!drafter_) return nullptr;
    if (auxiliary_generation_ && !generation_taps_)
        generation_taps_ = std::make_unique<core::DeviceArena>(max_window*drafter_->window_taps().layers.size()*
                                                             model_->geometry.n_embd*sizeof(float));
    return generation_taps_ ? static_cast<float*>(generation_taps_->base()) : drafter_->window_taps().rows;
}

executor::WindowExecutor& InferenceEngine::generation_window() {
    if (!greedy_window_)
        greedy_window_ = std::make_unique<executor::WindowExecutor>(model_->view(), *sequence_, experts_->cache,
                            execution_->stream, graph_ && !auxiliary_generation_, true,
                            drafter_ ? drafter_->taps(generation_taps()) : model::qwen4::TargetTaps{}, diagnostics_.kv_stats);
    return *greedy_window_;
}

struct GenerationQueue::Impl {
    explicit Impl(InferenceEngine& engine) : engine(engine), draft_owner(&primary), workspace(engine.graph_) {}
    using Work = InferenceEngine::GenerationWork;
    struct Lane {
        std::unique_ptr<state::ResidentSequenceLayout> layout;
        std::unique_ptr<state::ResidentSequence> sequence;
        std::unique_ptr<core::DeviceArena> taps;
        std::unique_ptr<executor::WindowExecutor> window;
        std::unique_ptr<model::qwen4::ImagePositions> image_positions;
        const int32_t* rotary = nullptr;
        std::unique_ptr<ConversationStore> conversations;
        Dflash2Decoder::LaneContext draft_image;
        int64_t draft_end = 0;
        std::unique_ptr<GenerationRequest> request;
        std::optional<Work> work;
        bool decoding = false;
        bool blocked_prefill = false;
    };
    InferenceEngine& engine;
    Lane primary;
    std::vector<std::unique_ptr<Lane>> secondary;
    Lane* draft_owner;
    executor::WindowExecutor::BatchWorkspace workspace;
    int decode_since_prefill = 0;

    size_t size() const { return (primary.work ? 1 : 0) + secondary.size(); }

    void swap_binding(Lane& lane) {
        using std::swap;
        swap(engine.sequence_layout_, lane.layout);
        swap(engine.sequence_, lane.sequence);
        swap(engine.generation_taps_, lane.taps);
        swap(engine.greedy_window_, lane.window);
        swap(engine.image_positions_, lane.image_positions);
        swap(engine.active_positions_, lane.rotary);
        engine.auxiliary_generation_ = !engine.auxiliary_generation_;
        engine.conversations_ = engine.auxiliary_generation_ ? lane.conversations.get() : engine.host_->conversations.get();
    }

    void bind_draft(Lane& lane) {
        auto* draft = engine.drafter_.get();
        if (!draft || draft_owner == &lane) return;
        if (draft_owner) {
            draft_owner->draft_end = draft->context_end();
            draft->save_lane_context(draft_owner->draft_end, draft_owner->draft_image);
        }
        draft->load_lane_context(lane.draft_image, lane.draft_end);
        lane.draft_image.clear();
        draft_owner = &lane;
    }

    bool admit(GenerationRequest& input) {
        if (size() >= InferenceEngine::max_window) return false;
        const bool main = !primary.work;
        Lane* lane = &primary;
        if (!main) {
            const auto& g = engine.model_->geometry;
            const auto s = core::qsa_shapes(g);
            const auto limit = engine.info_.context_cells;
            if (input.max_new <= 0 || input.prompt.size() + input.max_new > size_t(limit))
                throw std::invalid_argument("generation request exceeds the context limit");
            const auto requested = int64_t(input.prompt.size() + input.max_new);
            const auto capacity = std::min(limit, (requested + s.page_size-1)/s.page_size*s.page_size);
            const auto selection = kernels::qsa_selection_width(capacity, s);
            const auto resident = std::min(capacity, InferenceEngine::max_window*(selection/s.page_size + 2)*s.page_size);
            state::ResidentSequenceLayout layout(g, capacity, resident == capacity ? 0 : resident);
            size_t free, total;
            check(hipMemGetInfo(&free, &total), "read batch memory budget");
            // Keep space for a Prefill tap chunk and the sampler's split workspace.
            constexpr size_t headroom = 48ull << 20;
            const auto required = layout.bytes() + executor::WindowExecutor::workspace_bytes(g, capacity, engine.experts_->cache.slots());
            if (required + headroom > free) return false;
            auto candidate = std::make_unique<Lane>();
            candidate->layout = std::make_unique<state::ResidentSequenceLayout>(layout);
            candidate->conversations = engine.host_->conversations->make_lane();
            swap_binding(*candidate);
            try {
                engine.bind_sequence();
                engine.generation_window();
            } catch (...) {
                swap_binding(*candidate);
                throw;
            }
            swap_binding(*candidate);
            lane = candidate.get();
            secondary.push_back(std::move(candidate));
        }
        lane->request = std::make_unique<GenerationRequest>(std::move(input));
        auto& r = *lane->request;
        auto ready = std::move(r.events.prefill_yield);
        r.events.prefill_yield = [this, ready = std::move(ready)] { return size() > 1 || (ready && ready()); };
        r.events.window_budget = [this] {
            // Do not trade most of the speculative depth for a wider request count.
            // A suspended bulk Prefill has no Window rows to reserve. The
            // packer still checks the actual widths against the physical limit.
            const auto blocked = static_cast<size_t>(primary.blocked_prefill) +
                std::count_if(secondary.begin(), secondary.end(), [](const auto& lane) { return lane->blocked_prefill; });
            return std::clamp<size_t>(executor::WindowExecutor::max_batch_rows / std::max<size_t>(1, size() - blocked),
                                      InferenceEngine::max_window / 2, InferenceEngine::max_window);
        };
        r.events.prefill_budget = [this] {
            const auto writers = (primary.work && primary.decoding ? size_t{1} : size_t{0}) +
                std::count_if(secondary.begin(), secondary.end(), [](const auto& lane) { return lane->work && lane->decoding; });
            // Preserve the aggregate slice budget; a running Decode does not
            // consume any prompt rows and must not shrink each prompt slice.
            return (writers ? 512 : 1024) / std::max<size_t>(1, size() - writers);
        };
        lane->work.emplace(engine.generate_steps(r.prompt, r.max_new, r.max_width, r.draft_confidence, true, r.events,
                           r.sampling ? &*r.sampling : nullptr, r.turn_prefix, r.images, r.shared_prefix));
        return true;
    }

    void resume(Lane& lane) {
        if (!lane.work || lane.blocked_prefill) return;
        auto& work = *lane.work;
        const bool main = &lane == &primary;
        bind_draft(lane);
        if (!main) swap_binding(lane);
        work.resume();
        lane.decoding = !work.done() && work.state().window && work.state().window->decode;
        lane.blocked_prefill = !work.done() && work.state().prefill;
        if (!main) {
            if (work.done() && !work.state().failure && engine.sequence_) {
                try {
                    engine.conversations_->park_lane(*engine.sequence_, engine.model_->geometry);
                } catch (const std::exception& error) {
                    std::fprintf(stderr, "strata: cannot retain finished batch lane: %s\n", error.what());
                }
            }
            swap_binding(lane);
        }
        if (!work.done()) return;
        if (work.state().failure) {
            workspace.clear();
            if (lane.request->failed) lane.request->failed(work.state().failure);
        } else if (lane.request->done) lane.request->done(std::move(work.state().result));
        lane.work.reset();
        lane.request.reset();
    }

    void step() {
        // The primary's pre-captured Window writes directly to the drafter's
        // landing. Consume those taps before an auxiliary proposal reuses it.
        resume(primary);
        for (auto& lane : secondary) resume(*lane);
        std::erase_if(secondary, [&](const auto& lane) {
            if (lane->work) return false;
            if (lane->window) workspace.forget(*lane->window);
            if (draft_owner == lane.get()) draft_owner = nullptr;
            return true;
        });
        if (secondary.empty()) workspace.clear();
        std::array<Work::Window*, InferenceEngine::max_window> pending{};
        size_t count = 0;
        const auto gather = [&](Lane& lane) {
            if (lane.work && lane.work->state().window) pending[count++] = lane.work->state().window;
        };
        gather(primary);
        for (auto& lane : secondary) gather(*lane);
        for (size_t first = 0; first < count;) {
            int rows = pending[first]->item.tokens.size();
            size_t end = first + 1;
            for (; end < count && rows + pending[end]->item.tokens.size() <= executor::WindowExecutor::max_batch_rows; ++end)
                rows += pending[end]->item.tokens.size();
            if (end == first + 1) pending[first]->run();
            else {
                std::array<Work::Item, InferenceEngine::max_window> batch;
                for (size_t i = first; i < end; ++i) batch[i-first] = pending[i]->item;
                try {
                    executor::WindowExecutor::batch_and_commit(std::span(batch).first(end-first), workspace);
                    for (size_t i = first; i < end; ++i) pending[i]->item.result = batch[i-first].result;
                    if (engine.diagnostics_.decode_timing)
                        std::fprintf(stderr, "Window batch: requests=%zu rows=%d\n", end-first, rows);
                } catch (...) {
                    for (size_t i = first; i < end; ++i) pending[i]->failure = std::current_exception();
                }
            }
            first = end;
        }
        const bool decoding = std::any_of(pending.begin(), pending.begin()+count,
                                          [](const auto* window) { return window->decode; });
        std::array<Lane*, InferenceEngine::max_window> waiting{};
        std::array<executor::PrefillItem, InferenceEngine::max_window> chunks;
        size_t n = 0;
        int64_t chunk_rows = 0;
        const auto gather_prefill = [&](Lane& lane) {
            if (auto* ready = lane.work ? lane.work->state().prefill : nullptr) {
                waiting[n] = &lane;
                chunks[n++] = ready->item;
                chunk_rows += ready->item.tokens.size();
            }
        };
        gather_prefill(primary);
        for (auto& lane : secondary) gather_prefill(*lane);
        if (n) {
            // Several Decode rounds can reuse the resident weights before the
            // next loan. Bound the burst so a steady stream of short jobs cannot
            // starve a prompt that already holds a place in the queue.
            constexpr int decode_burst = 4;
            if (decoding && ++decode_since_prefill < decode_burst) return;
            decode_since_prefill = 0;
            try {
                executor::run_prefill_batch(std::span(chunks).first(n), engine.model_->view(), engine.experts_->source,
                    engine.experts_->cache, engine.execution_->stream, engine.execution_->gemm, engine.diagnostics_.kv_stats);
                if (engine.diagnostics_.decode_timing)
                    std::fprintf(stderr, "Prefill batch: requests=%zu rows=%lld\n", n, (long long)chunk_rows);
            } catch (...) {
                for (size_t i = 0; i < n; ++i) waiting[i]->work->state().prefill->failure = std::current_exception();
            }
            for (size_t i = 0; i < n; ++i) waiting[i]->blocked_prefill = false;
        } else decode_since_prefill = 0;
    }
};

GenerationQueue::GenerationQueue(InferenceEngine& engine) : impl_(std::make_unique<Impl>(engine)) {}
GenerationQueue::~GenerationQueue() = default;
bool GenerationQueue::admit(GenerationRequest& request) { return impl_->admit(request); }
bool GenerationQueue::active() const { return impl_->size() != 0; }
void GenerationQueue::step() {
    impl_->step();
    if (!active()) impl_->bind_draft(impl_->primary);
}

executor::WindowExecutor& InferenceEngine::window() {
    if (!sequence_) throw std::logic_error("start the sequence with Prefill before decoding");
    if (!window_)
        window_ = std::make_unique<executor::WindowExecutor>(model_->view(), *sequence_, experts_->cache, execution_->stream, graph_, false, model::qwen4::TargetTaps{}, diagnostics_.kv_stats);
    return *window_;
}

std::span<const float> InferenceEngine::decode(int32_t token) {
    try {
        const model::qwen4::RotaryBinding positions(active_positions_);
        const auto logits = window().append(token);
        conversations_->next_logits.assign(logits.begin(), logits.end());
        return logits;
    } catch (...) {
        // A failed in-place Window may have advanced only some layers.
        discard_sequence();
        throw;
    }
}

std::span<const float> InferenceEngine::verify(std::span<const int32_t> tokens) {
    const model::qwen4::RotaryBinding positions(active_positions_);
    return window().verify(tokens);
}

void InferenceEngine::commit(int accepted) {
    try {
        const model::qwen4::RotaryBinding positions(active_positions_);
        window().commit(accepted);
        if (accepted) conversations_->next_logits = window().read_logits(accepted-1);
    } catch (...) {
        discard_sequence();
        throw;
    }
}

uint64_t InferenceEngine::draft_context_fingerprint() const {
    if (!drafter_ || !drafter_->has_context(committed())) return 0;
    const auto draft = drafter_->save_context(committed());
    return core::session_hash64(draft.data(), draft.size(), 0);
}

void InferenceEngine::report_kv_stats() const {
    if (!sequence_ || !sequence_->streamed()) return;
    kernels::KvStreamCounters total;
    const auto& g = model_->geometry;
    for (int64_t layer = 0; layer < g.n_qsa_layers(); ++layer) {
        const auto c = kernels::kv_stream_counters(sequence_->qsa(layer).map);
        total.misses += c.misses;
        total.lookups += c.lookups;
        total.calls += c.calls;
        total.overflow |= c.overflow;
    }
    const auto page = kernels::kv_block_bytes(core::qsa_shapes(g), kernels::kKvInt8);
    std::fprintf(stderr, "Window KV: %llu selected-page misses / %llu lookups, %llu miss-fill bytes (mapped host reads), %llu resolves\n",
                 static_cast<unsigned long long>(total.misses), static_cast<unsigned long long>(total.lookups),
                 static_cast<unsigned long long>(total.misses * page), static_cast<unsigned long long>(total.calls));
    if (total.overflow) throw std::runtime_error("Window selection exceeded KV residency");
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
            const auto read = [&](const auto* ptr, size_t bytes) {
                if (seq.streamed()) mix({reinterpret_cast<const uint8_t*>(ptr), bytes});
                else device(ptr, bytes);
            };
            read(base, full*s.n_head_kv*stride*sizeof(*base));
            if (rem) for (int64_t h = 0; h < s.n_head_kv; ++h)
                read(base+(full*s.n_head_kv+h)*stride, rem*cols*sizeof(*base));
        };
        kv(seq.streamed() ? st.host_cpu.k_q : st.k, s.head_dim);
        kv(seq.streamed() ? st.host_cpu.v_q : st.v, s.head_dim);
        kv(seq.streamed() ? st.host_cpu.k_scale : st.k_scale, s.head_dim/kernels::KV_Q8_GROUP);
        kv(seq.streamed() ? st.host_cpu.v_scale : st.v_scale, s.head_dim/kernels::KV_Q8_GROUP);
        device(st.index_tail, (pos%s.idx_block)*s.idx_dim*sizeof(float));
        device(st.index_dead, s.idx_dim*sizeof(float));
        device(st.index_pooled, (pos/s.idx_block)*s.idx_dim*sizeof(float));
        device(st.index_position, sizeof(int32_t));
    }
    return hash;
}

ModelResidency::ModelResidency(EngineConfig config) : config_(std::move(config)) {}
ModelResidency::~ModelResidency() {
    engine_.reset();
    core::release_conversation_copy_resources();
}

InferenceEngine& ModelResidency::load(int generation_width) {
    if (engine_) return *engine_;
    const auto& config = config_;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto elapsed = [](auto from) { return std::chrono::duration<double>(Clock::now() - from).count(); };
    if (config.context_cells < 2 || config.context_cells > 524288)
        throw std::invalid_argument("logical context capacity must be between 2 and 524288 cells");
    if (config.resident_kv_cells < 0 || config.resident_kv_cells > config.context_cells)
        throw std::invalid_argument("resident KV capacity exceeds logical context or is negative");
    check(hipSetDevice(0), "select the Workstation GPU");
    hipDeviceProp_t device{};
    check(hipGetDeviceProperties(&device, 0), "read Workstation GPU properties");
    const std::string arch = device.gcnArchName;
    if (arch.substr(0, arch.find(':')) != "gfx906" || device.warpSize != 64)
        throw std::runtime_error("this engine requires a gfx906 GPU with wave64");

    const bool warm = host_ != nullptr;
    std::string err;
    if (!host_) {
        auto prepared = std::make_unique<InferenceEngine::HostModel>();
        auto& host = *prepared;
        auto& g = host.geometry;
        const auto shards = gguf_split_paths(config.model);
        {
            const GgufFile meta(shards.front());
            int64_t top_k;
            if (!core::geometry_from_gguf(meta, g, top_k, err)) throw std::runtime_error(err);
            if (!(err = core::compiled_geometry_mismatch(g)).empty()) throw std::runtime_error(err);
            for (const auto* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"})
                if (const auto* v = meta.get(key); v && v->u < static_cast<uint64_t>(g.n_vocab)) host.stop_ids.push_back(v->u);
            const auto prefix = std::string(model_family_arch(g.family));
            if (const auto* v = meta.get(prefix + ".rope.freq_base"); v && v->num() > 1) host.rope.freq_base = v->num();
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
                !kernels::ple_consts_from_arrays(mult, vocab, offsets, 0, host.ple_constants, err)) throw std::runtime_error(err);
        }
        const auto fixture_layer = config.diagnostics.qsa_fixture_layer;
        if (!config.diagnostics.qsa_fixture.empty() &&
            (fixture_layer < 0 || fixture_layer >= host.geometry.n_layers || !core::is_qsa_layer(host.geometry, fixture_layer)))
            throw std::invalid_argument("QSA fixture layer is not a QSA layer in this model");
        if (!config.diagnostics.moe_fixture.empty() &&
            (config.diagnostics.moe_fixture_layer < 0 || config.diagnostics.moe_fixture_layer >= host.geometry.n_layers))
            throw std::invalid_argument("MoE fixture layer is out of range");
        if (!kernels::cpu::expert_layout_load(config.pack, g.n_layers, g.n_expert, err)) throw std::runtime_error(err);
        const auto& layout = kernels::cpu::expert_layout();
        if (!layout.native || layout.fmt.size() != static_cast<size_t>(g.n_layers))
            throw std::runtime_error("a native Qwen4 expert pack is required");
        host.expert_weights.reserve(g.n_layers);
        for (const auto& f : layout.fmt) {
            if (f.n_embd != g.n_embd || f.n_ff != g.n_ff ||
                !kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff))
                throw std::runtime_error("expert pack contains a format or shape that the GPU cannot run");
            const auto w = kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
            if (w.up_off != f.up_off || w.down_off != f.down_off || w.bytes != f.bytes)
                throw std::runtime_error("native expert kernel layout does not match the pack");
            host.expert_weights.push_back({w, kernels::native_expert_i8_supported(w)});
        }

        std::set<std::string> skip;
        if (!core::NativeDense::served_names(shards, true, skip, err) ||
            !core::NativeDense::keep_unquantized_ple_key(config.pack, skip, err))
            throw std::runtime_error(err);
        skip.insert("output.weight");
        skip.insert("token_embd.weight");
        uint64_t canonical_bytes;
        if (!core::WeightTable::pool_bytes(config.pack, canonical_bytes, err, &skip)) throw std::runtime_error(err);
        host.canonical = std::make_unique<core::PinnedArena>(canonical_bytes, false);
        if (!host.canonical->valid()) throw std::runtime_error(host.canonical->note());
        if (!host.weights.load(config.pack, host.canonical->data(), canonical_bytes, err, &skip, /*host=*/true) ||
            !core::NativeDense::prepare(shards, host.weights, host.dense, err, true) ||
            !core::NativeHead::prepare(shards, g.n_embd, g.n_vocab, host.head, err) ||
            !core::NativeEmbed::prepare(shards, g.n_embd, g.n_vocab, host.embed, err))
            throw std::runtime_error(err);
        const auto* output = host.weights.find("output.weight");
        if (!output || output->ne0 != g.n_embd || output->ne1 != g.n_vocab)
            throw std::runtime_error("output weight does not match model geometry");
        kernels::PleIoOptions ple_io;
        ple_io.mode = kernels::PleIo::Mmap;
        ple_io.lock = true;
        if (!host.ple.open(config.ple, err, ple_io)) throw std::runtime_error(err);
        if (std::string_view(host.ple.format()) != "BF16") throw std::runtime_error("the PLE table must use BF16");

        int64_t profile_slots;
        if (!core::read_expert_profile(config.expert_profile, g.n_layers, g.n_expert, host.ranked, profile_slots, err))
            throw std::runtime_error(err);
        host.experts.set_gguf(config.model);
        if (!host.experts.open(config.pack, g.n_layers, g.n_expert, 0, err)) throw std::runtime_error(err);
        core::SessionInputs inputs;
        inputs.native_shards = shards;
        inputs.ple = config.ple;
        inputs.pack = config.pack;
        inputs.experts = host.experts.model_inputs();
        auto files = core::session_model_inputs(inputs);
        files.push_back({"dense manifest", config.pack + "/index.txt"});
        files.push_back({"dense pack", config.pack + "/dense.bin", true});
        if (!config.draft_model.empty())
            files.push_back({config.draft_block_input ? "draft block input" : "draft output", config.draft_model});
        host.conversations = std::make_unique<ConversationStore>(config.session_cache_bytes, std::move(files), host.rope,
                                                                  config.draft_vocab, config.diagnostics.kv_stats);
        host_ = std::move(prepared);
    }
    const auto upload_start = Clock::now();
    auto& host = *host_;
    const auto& g = host.geometry;
    auto engine = std::unique_ptr<InferenceEngine>(new InferenceEngine);
    engine->host_ = &host;
    engine->graph_ = config.graph;
    engine->diagnostics_ = config.diagnostics;
    engine->execution_ = std::make_unique<InferenceEngine::ExecutionContext>();
    auto& exec = *engine->execution_;
    exec.gemm_config = config.gemm;
    exec.gemm = backend::hip::bind_gemm(exec.stream, &exec.gemm_config, &host.tuning);
    auto& model = *(engine->model_ = std::make_unique<InferenceEngine::Model>(host));
    model.diagnostics = config.diagnostics;
    const auto canonical_bytes = host.weights.report().arena_bytes;
    model.canonical = std::make_unique<core::DeviceArena>(canonical_bytes);
    check(hipMemcpy(model.canonical->base(), host.canonical->data(), canonical_bytes, hipMemcpyHostToDevice), "upload canonical weights");
    model.weights = host.weights.device_view(host.canonical->data(), model.canonical->base());
    if (!model.dense.upload(host.dense, model.weights, err) || !model.weights.bind_qwen4(g, err) ||
        !model.embed.bind(host.embed, err) || !model.head.upload(host.head, err))
        throw std::runtime_error(err);
    model.ple_weights = model::qwen4::bind_ple(model.weights);
    model.head_weights = model::qwen4::bind_head(model.weights);
    if (!config.draft_model.empty())
        engine->drafter_ = std::make_unique<Dflash2Decoder>(config.draft_model, config.draft_vocab, model.view(),
                                                          config.draft_block_input, host.head, host.draft);

    const auto& ranked = host.ranked;
    const auto plan = MemoryPlanner::plan(g, config, kernels::cpu::expert_layout(), ranked);
    auto& experts = *(engine->experts_ = std::make_unique<InferenceEngine::ExpertMemory>(host.experts));
    const auto expert_pin_start = Clock::now();
    if (!experts.source.pin(err) || !experts.cache.open_sized(plan.slot_bytes, g.n_layers, g.n_expert, err))
        throw std::runtime_error(err);
    const auto expert_upload_start = Clock::now();
    uint64_t expert_payload = 0;
    experts.transfer_pending = true;
    for (size_t i = 0; i < ranked.size(); ++i) {
        const auto [layer, expert] = ranked[i];
        const auto slot = experts.cache.admit(layer, expert);
        const auto* blob = experts.source.blob_at(layer, expert);
        if (slot == core::kNotResident || !blob) throw std::runtime_error("cannot bind an expert to its device slot");
        if (!experts.cache.fill_slot_queued(slot, blob, err, plan.slot_bytes[i])) throw std::runtime_error(err);
        expert_payload += plan.slot_bytes[i];
    }
    if (!experts.cache.sync_queued(err)) throw std::runtime_error(err);
    experts.transfer_pending = false;
    std::fprintf(stderr, "Model experts: pin and allocate=%.6f s upload=%.6f s payload=%llu bytes\n",
                 std::chrono::duration<double>(expert_upload_start - expert_pin_start).count(), elapsed(expert_upload_start),
                 static_cast<unsigned long long>(expert_payload));
    const auto [layer, expert] = ranked.front();
    if (!warm && !experts.cache.verify_slot(experts.cache.slot_of(layer, expert), experts.source.blob_at(layer, expert),
                                            err, plan.slot_bytes.front()))
        throw std::runtime_error(err);

    engine->conversations_ = host.conversations.get();
    engine->conversations_->set_draft(engine->drafter_.get());
    engine->sequence_layout_ = std::make_unique<state::ResidentSequenceLayout>(plan.sequence);
    engine->info_ = {device.name, g.n_layers, canonical_bytes + model.dense.allocated_bytes() + model.head.weight_bytes(),
                     host.ple.rows(), plan.sequence.bytes(), plan.sequence.host_bytes(), config.context_cells,
                     plan.sequence.resident_cells(), experts.cache.resident(), g.n_layers * g.n_expert, g.n_embd};
    const auto graph_start = Clock::now();
    if (generation_width) engine->prepare_generation(generation_width);
    const auto restore_start = Clock::now();
    if (engine->conversations_->suspended()) {
        engine->bind_sequence();
        engine->conversations_->resume(*engine->sequence_, g);
    }
    std::fprintf(stderr, "Model load: %s host=%.6f s device=%.6f s generation=%.6f s restore=%.6f s\n",
                 warm ? "RAM" : "cold", std::chrono::duration<double>(upload_start - start).count(),
                 std::chrono::duration<double>(graph_start - upload_start).count(),
                 std::chrono::duration<double>(restore_start - graph_start).count(), elapsed(restore_start));
    engine_ = std::move(engine);
    return *engine_;
}

void ModelResidency::suspend() {
    if (!engine_) return;
    const auto start = std::chrono::steady_clock::now();
    engine_->require_committed_window();
    if (engine_->sequence_) host_->conversations->suspend(*engine_->sequence_, host_->geometry);
    const auto release = std::chrono::steady_clock::now();
    engine_.reset();
    core::release_conversation_copy_resources();
    std::fprintf(stderr, "Model suspend: session=%.6f s device=%.6f s\n",
                 std::chrono::duration<double>(release - start).count(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - release).count());
}

}  // namespace strata::runtime
