#include "strata/runtime/engine.hpp"
#include "serve.hpp"
#include "vision_input.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr auto usage =
    "Usage: strata --pack DIR --native GGUF --ple-gguf GGUF --expert-profile FILE\n"
    "                      [--max-context CELLS] [--kv-resident CELLS] [--tokens-file FILE --logits-file FILE [--follow-file FILE]]\n"
    "                      [--window-width 1..8 | --window-cycle] [--commit-prefix 1..8] [--reject-first] [--state-fingerprint] [--eager]\n"
    "                      [--tokens-file FILE --max-new N [--draft-model PACK --draft-conf P|auto --draft-tap STYLE]]\n"
    "                      [--save-session FILE] [--restore-session FILE] [--check-resume FILE]\n"
    "                      [--interleave-file FILE --session-cache-mib MIB] [--extend-file FILE] [--vision-embeddings FILE]\n"
    "                      [--serve [--window-width 1..8] [--draft-model PACK --draft-vocab FILE --draft-conf P|auto --draft-tap STYLE]]\n"
    "                      [--rocblas-tuning PATH] [--trace-gemm] [--trace-operators] [--gemm-fixture PREFIX --gemm-fixture-shape T,N,K,LDC[,L]]\n"
    "                      [--qsa-fixture DIR --qsa-fixture-layer L [--qsa-fixture-last]] [--moe-fixture DIR --moe-fixture-layer L]\n"
    "                      [--kv-stats] [--decode-timing] [--dump-first-logits PREFIX]\n"
    "Read whitespace-separated token IDs. Generate greedy tokens, or write committed fixed-token logits as FP32.\n";

struct Command {
    strata::runtime::EngineConfig config;
    std::string tokens;
    std::string logits;
    std::string follow;
    std::string embeddings;
    std::string dump_first_logits;
    std::string save, restore, interleave, extend, check_resume;
    int width = 0;
    int max_new = 0;
    std::optional<double> draft_confidence = 0.55;
    int keep = strata::runtime::InferenceEngine::max_window;
    bool reject_first = false;
    bool fingerprint = false;
    bool serve = false;
    bool window_cycle = false;
};

std::vector<int32_t> read_tokens(const std::string& file, bool allow_empty = false) {
    std::ifstream input(file);
    std::vector<int32_t> tokens;
    int32_t token;
    while (input >> token) tokens.push_back(token);
    if (!input.eof() || (!allow_empty && tokens.empty())) throw std::runtime_error("cannot read token IDs: " + file);
    return tokens;
}

void write_logits(std::ofstream& out, std::span<const float> logits) {
    if (!std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("non-finite logits");
    out.write(reinterpret_cast<const char*>(logits.data()), logits.size_bytes());
    if (!out) throw std::runtime_error("cannot write logits");
}

Command parse(int argc, char** argv) {
    Command command;
    auto& config = command.config;
    std::vector<std::string_view> fixture_prefixes;
    std::vector<strata::backend::hip::GemmFixture> fixtures;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        const auto value = [&]() -> std::string_view {
            if (++i == argc || std::string_view(argv[i]).starts_with("--"))
                throw std::invalid_argument("missing value for " + std::string(option));
            return argv[i];
        };
        if (option == "--pack") config.pack = value();
        else if (option == "--native") config.model = value();
        else if (option == "--ple-gguf") config.ple = value();
        else if (option == "--expert-profile") config.expert_profile = value();
        else if (option == "--rocblas-tuning") config.gemm.tuning_table = value();
        else if (option == "--kv-stats") config.diagnostics.kv_stats = true;
        else if (option == "--decode-timing") config.diagnostics.decode_timing = true;
        else if (option == "--dump-first-logits") command.dump_first_logits = value();
        else if (option == "--trace-gemm") config.gemm.diagnostics.trace = true;
        else if (option == "--trace-operators") {
            config.diagnostics.trace_operators = true;
            config.gemm.diagnostics.trace = true;
        }
        else if (option == "--qsa-fixture") config.diagnostics.qsa_fixture = value();
        else if (option == "--qsa-fixture-last") config.diagnostics.qsa_fixture_last = true;
        else if (option == "--moe-fixture") config.diagnostics.moe_fixture = value();
        else if (option == "--qsa-fixture-layer" || option == "--moe-fixture-layer") {
            const auto text = value();
            auto& layer = option == "--qsa-fixture-layer" ? config.diagnostics.qsa_fixture_layer : config.diagnostics.moe_fixture_layer;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), layer);
            if (error != std::errc{} || end != text.data() + text.size() || layer < 0)
                throw std::invalid_argument(std::string(option) + " requires a non-negative layer index");
        }
        else if (option == "--gemm-fixture") fixture_prefixes.emplace_back(value());
        else if (option == "--gemm-fixture-shape") {
            auto text = value();
            auto& fixture = fixtures.emplace_back();
            const auto invalid = [] { throw std::invalid_argument("--gemm-fixture-shape requires T,N,K,LDC[,L] in physical elements"); };
            for (size_t n = 0; n < fixture.shape.size(); ++n) {
                const auto comma = text.find(',');
                const auto field = text.substr(0, comma);
                const auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), fixture.shape[n]);
                if (error != std::errc{} || end != field.data() + field.size() || fixture.shape[n] <= 0) invalid();
                if (comma == std::string_view::npos) {
                    if (n + 1 != fixture.shape.size()) invalid();
                    text = {};
                } else {
                    text.remove_prefix(comma + 1);
                    if (text.empty()) invalid();
                }
            }
            if (!text.empty()) {
                const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), fixture.layer);
                if (error != std::errc{} || end != text.data() + text.size() || fixture.layer < 0) invalid();
            }
            if (fixture.shape[3] < fixture.shape[1]) throw std::invalid_argument("GEMM fixture output stride is less than N");
        }
        else if (option == "--tokens-file") command.tokens = value();
        else if (option == "--logits-file") command.logits = value();
        else if (option == "--follow-file") command.follow = value();
        else if (option == "--vision-embeddings") command.embeddings = value();
        else if (option == "--save-session") command.save = value();
        else if (option == "--restore-session") command.restore = value();
        else if (option == "--interleave-file") command.interleave = value();
        else if (option == "--extend-file") command.extend = value();
        else if (option == "--check-resume") command.check_resume = value();
        else if (option == "--serve") command.serve = true;
        else if (option == "--session-cache-mib" || option == "--vram-reserve-mib") {
            const auto text = value();
            uint64_t mib = 0;
            const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), mib);
            if (err != std::errc{} || end != text.data() + text.size() || mib > (UINT64_MAX >> 20))
                throw std::invalid_argument("invalid " + std::string(option) + " value");
            if (option == "--session-cache-mib") config.session_cache_bytes = mib << 20;
            else config.reserve_bytes = mib << 20;
        }
        else if (option == "--draft-model") config.draft_model = value();
        else if (option == "--draft-vocab") config.draft_vocab = value();
        else if (option == "--draft-tap") {
            const auto text = value();
            if (text == "block-input") config.draft_block_input = true;
            else if (text == "output") config.draft_block_input = false;
            else throw std::invalid_argument("invalid --draft-tap value");
        } else if (option == "--draft-conf") {
            const auto text = value();
            if (text == "auto") {
                command.draft_confidence.reset();
                continue;
            }
            double threshold;
            const auto [end, err] = std::from_chars(text.data(), text.data()+text.size(), threshold);
            if (err != std::errc{} || end != text.data()+text.size() || !std::isfinite(threshold) ||
                threshold < 0 || threshold > 1)
                throw std::invalid_argument("invalid --draft-conf value");
            command.draft_confidence = threshold;
        } else if (option == "--max-new") {
            const auto text = value();
            const auto [end, err] = std::from_chars(text.data(), text.data()+text.size(), command.max_new);
            if (err != std::errc{} || end != text.data()+text.size() || command.max_new < 1)
                throw std::invalid_argument("invalid --max-new value");
        } else if (option == "--window-width" || option == "--commit-prefix") {
            auto& result = option == "--window-width" ? command.width : command.keep;
            const auto text = value();
            const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), result);
            if (err != std::errc{} || end != text.data()+text.size() || result < 1 ||
                result > strata::runtime::InferenceEngine::max_window)
                throw std::invalid_argument("invalid width or prefix length");
        } else if (option == "--window-cycle") command.window_cycle = true;
        else if (option == "--reject-first") command.reject_first = true;
        else if (option == "--eager") config.graph = false;
        else if (option == "--state-fingerprint") command.fingerprint = true;
        else if (option == "--max-context" || option == "--kv-resident") {
            auto& cells = option == "--max-context" ? config.context_cells : config.resident_kv_cells;
            const auto text = value();
            const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), cells);
            if (err != std::errc{} || end != text.data() + text.size() || cells < 1)
                throw std::invalid_argument("invalid " + std::string(option) + " value");
        } else {
            throw std::invalid_argument("unknown option: " + std::string(option));
        }
    }
    const auto check_layer_fixture = [&](std::string_view kind, const std::string& path, int layer) {
        if (path.empty() != (layer < 0) || (!path.empty() && (command.serve || command.tokens.empty() ||
            command.logits.empty() || command.max_new || !command.restore.empty() || !command.interleave.empty())))
            throw std::invalid_argument(std::string(kind) + " fixture requires a layer and a cold fixed-token logit run");
    };
    check_layer_fixture("QSA", config.diagnostics.qsa_fixture, config.diagnostics.qsa_fixture_layer);
    if (config.diagnostics.qsa_fixture_last && (config.diagnostics.qsa_fixture.empty() || !command.extend.empty()))
        throw std::invalid_argument("--qsa-fixture-last requires --qsa-fixture without --extend-file");
    check_layer_fixture("MoE", config.diagnostics.moe_fixture, config.diagnostics.moe_fixture_layer);
    if (fixture_prefixes.size() != fixtures.size())
        throw std::invalid_argument("--gemm-fixture and --gemm-fixture-shape must be used in pairs");
    for (size_t i = 0; i < fixture_prefixes.size(); ++i) {
        auto& request = fixtures[i];
        request.prefix = fixture_prefixes[i];
        if (request.prefix.empty()) throw std::invalid_argument("empty GEMM fixture prefix");
        for (const auto& fixture : config.gemm.diagnostics.fixtures)
            if (fixture.prefix == request.prefix || (fixture.shape == request.shape &&
                (fixture.layer == request.layer || fixture.layer < 0 || request.layer < 0)))
                throw std::invalid_argument("GEMM fixture prefixes and selectors must be unique");
        config.gemm.diagnostics.fixtures.push_back(std::move(request));
    }
    if (config.pack.empty() || config.model.empty() || config.ple.empty() || config.expert_profile.empty())
        throw std::invalid_argument("--pack, --native, --ple-gguf and --expert-profile are required");
    if (command.window_cycle && (command.serve || command.max_new || command.follow.empty() || command.width || command.reject_first))
        throw std::invalid_argument("--window-cycle requires a fixed follow file, without --window-width or --reject-first");
    if (!config.draft_vocab.empty() && config.draft_model.empty())
        throw std::invalid_argument("--draft-vocab requires --draft-model");
    if (command.serve) {
        if (!command.tokens.empty() || !command.logits.empty() || !command.follow.empty() || !command.embeddings.empty() || command.max_new ||
            !command.save.empty() || !command.restore.empty() || !command.check_resume.empty() ||
            !command.interleave.empty() || !command.extend.empty() || command.reject_first || command.fingerprint)
            throw std::invalid_argument("--serve does not accept CLI workload options");
        if (!command.width) command.width = config.draft_model.empty() ? 1 : strata::runtime::InferenceEngine::max_window;
        return command;
    }
    if (!command.dump_first_logits.empty()) throw std::invalid_argument("--dump-first-logits requires --serve");
    if ((!command.restore.empty() || !command.save.empty() || !command.interleave.empty() || !command.extend.empty() || !command.embeddings.empty()) &&
        command.tokens.empty())
        throw std::invalid_argument("session options require --tokens-file");
    if (!command.check_resume.empty() && (!command.max_new || command.save.empty()))
        throw std::invalid_argument("--check-resume requires --max-new and --save-session");
    if (!command.interleave.empty() && !config.session_cache_bytes)
        throw std::invalid_argument("--interleave-file requires --session-cache-mib");
    if (command.max_new > 0) {
        if (command.tokens.empty() || !command.logits.empty() || !command.follow.empty() || command.reject_first ||
            !command.interleave.empty() || !command.extend.empty())
            throw std::invalid_argument("generation takes --tokens-file and no fixed-token replay options");
        if (!command.width) command.width = config.draft_model.empty() ? 1 : strata::runtime::InferenceEngine::max_window;
    } else {
        if (command.tokens.empty() != command.logits.empty() || (!command.follow.empty() && command.tokens.empty()))
            throw std::invalid_argument("--tokens-file and --logits-file must be used together for a fixed run");
        if (!config.draft_model.empty() && command.restore.empty())
            throw std::invalid_argument("--draft-model requires --max-new or a matching --restore-session");
        if (!command.width) command.width = 1;
    }
    return command;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    Command command;
    try {
        command = parse(argc, argv);
    } catch (const std::invalid_argument& error) {
        std::cerr << "strata: " << error.what() << '\n' << usage;
        return 2;
    }
    try {
        if (command.serve)
            return strata::app::serve(command.config, command.width, command.draft_confidence, command.dump_first_logits);
        const auto tokens = command.tokens.empty() ? std::vector<int32_t>{} : read_tokens(command.tokens);
        const auto follow = command.follow.empty() ? std::vector<int32_t>{} : read_tokens(command.follow);
        const auto interleave = command.interleave.empty() ? std::vector<int32_t>{} : read_tokens(command.interleave);
        const auto suffix = command.extend.empty() ? std::vector<int32_t>{} : read_tokens(command.extend);
        const bool check_resume = !command.check_resume.empty();
        const auto resume_suffix = check_resume ? read_tokens(command.check_resume, true) : std::vector<int32_t>{};
        const auto elapsed = [](auto start) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
        if (tokens.size() + suffix.size() + follow.size() + command.max_new > static_cast<uint64_t>(command.config.context_cells))
            throw std::runtime_error("prompt and continuation do not fit the selected context");
        strata::runtime::ModelResidency residency(command.config);
        auto* engine = &residency.load();
        const auto& info = engine->load_info();
        const auto images = command.embeddings.empty() ? std::vector<strata::model::qwen4::ImageInput>{} :
                            strata::app::read_vision_input(command.embeddings, tokens, info.embedding_width);
        std::cout << "Loaded Qwen4 on " << info.device << ": " << info.layers << " bound layers, "
                  << info.dense_bytes << " device weight bytes, " << info.ple_rows << " PLE table rows, "
                  << info.resident_experts << '/' << info.total_experts << " resident experts\n"
                  << "Planned INT8 sequence storage: " << info.context_cells << " logical cells, "
                  << info.resident_kv_cells << " resident cells, " << info.sequence_bytes << " device bytes, "
                  << info.host_kv_bytes << " pinned host bytes\n";
        if (command.max_new) {
            engine->prepare_generation(command.width);
            const auto start = std::chrono::steady_clock::now();
            if (!command.restore.empty()) {
                const auto bytes = engine->restore_session(command.restore);
                std::cout << "SSD restore: " << bytes << " bytes in " << elapsed(start) << " s\n";
            }
            const auto generation = engine->generate(tokens, command.max_new, command.width, command.draft_confidence,
                                                     !command.restore.empty(), {}, nullptr, 0, images);
            if (!command.restore.empty())
                std::cout << "Restore to first pick: " << elapsed(start) - generation.decode_seconds << " s\n";
            std::cout << "Generated tokens:";
            for (const auto token : generation.tokens) std::cout << ' ' << token;
            std::cout << "\nPrompt with first Window and draft context: " << tokens.size() - generation.reused
                      << " new tokens, " << generation.reused << " reused, in "
                      << generation.prefill_seconds << " s\nGenerated " << generation.tokens.size() << " tokens in "
                      << generation.decode_seconds << " s (" << generation.tokens.size()/generation.decode_seconds
                      << " tok/s), " << generation.windows << " windows\n";
            if (!command.config.draft_model.empty()) {
                const auto rate = generation.proposed ? 100.0*generation.accepted/generation.proposed : 0.0;
                std::cout << "DFlash2 accepted " << generation.accepted << '/' << generation.proposed
                          << " proposed tokens (" << rate << "%)\n";
            }
            if (command.fingerprint) std::cout << "Effective state: " << std::hex << engine->state_fingerprint() << std::dec << '\n';
            if (check_resume) {
                auto next = tokens;
                next.insert(next.end(), generation.tokens.begin(), generation.tokens.end());
                next.insert(next.end(), resume_suffix.begin(), resume_suffix.end());
                const auto draft_before = engine->draft_context_fingerprint();
                const auto save_start = std::chrono::steady_clock::now();
                const auto snapshot_bytes = engine->save_session(command.save);
                std::cout << "SSD save: " << snapshot_bytes << " bytes in " << elapsed(save_start) << " s\n";
                const auto live = engine->generate(next, command.max_new, command.width, command.draft_confidence, true, {}, nullptr, 0, images);
                const auto live_state = engine->state_fingerprint();
                const auto restore_start = std::chrono::steady_clock::now();
                engine->restore_session(command.save);
                const auto restore_seconds = elapsed(restore_start);
                if (engine->draft_context_fingerprint() != draft_before)
                    throw std::runtime_error("restored DFlash2 context differs from the saved context");
                const auto recovered = engine->generate(next, command.max_new, command.width, command.draft_confidence, true, {}, nullptr, 0, images);
                if (live.reused != static_cast<int64_t>(next.size()-resume_suffix.size()) ||
                    live.tokens != recovered.tokens || live.windows != recovered.windows || live.accepted != recovered.accepted ||
                    live.proposed != recovered.proposed || live.reused != recovered.reused || live_state != engine->state_fingerprint())
                    throw std::runtime_error("restored generation differs from live generation");
                std::cout << "SSD generation resume: " << recovered.reused << " reused, " << resume_suffix.size()
                          << " new; restore " << restore_seconds << " s; restore to first pick "
                          << restore_seconds + recovered.prefill_seconds << " s; " << recovered.accepted << '/'
                          << recovered.proposed << " accepted; equal tokens, target state, restored draft context, and draft counts\n";
            }
        } else if (!tokens.empty()) {
            auto resume_start = std::chrono::steady_clock::now();
            if (!command.restore.empty()) {
                const auto bytes = engine->restore_session(command.restore);
                std::cout << "SSD restore: " << bytes << " bytes in " << elapsed(resume_start) << " s\n";
            }
            const auto start = std::chrono::steady_clock::now();
            int64_t reused = 0;
            const auto logits = engine->prefill_reusing(tokens, reused, images);
            const auto seconds = elapsed(start);
            const auto reread = tokens.size() - reused;
            std::ofstream out(command.logits, std::ios::binary);
            if (!out) throw std::runtime_error("cannot open logits output: " + command.logits);
            if (!logits.empty()) write_logits(out, logits);
            std::cout << "Prefill with workspace loan and final head: " << reread << " tokens in " << seconds
                      << " s (" << reread / seconds << " tok/s); " << reused << " reused; " << logits.size() << " logits\n";
            if (!interleave.empty()) {
                // Build the Window before parking; restoration must preserve
                // its pointer binding. The rejected row cannot change A.
                engine->verify(std::span(tokens).last(1));
                engine->commit(0);
                const auto before = engine->state_fingerprint();
                engine->prefill_reusing(interleave, reused);
                if (reused == static_cast<int64_t>(tokens.size()))
                    throw std::runtime_error("interleave input extends the first session instead of switching away");
                resume_start = std::chrono::steady_clock::now();
                engine->prefill_reusing(tokens, reused, images);
                const auto check_start = std::chrono::steady_clock::now();
                const auto restore_seconds = std::chrono::duration<double>(check_start - resume_start).count();
                if (reused != static_cast<int64_t>(tokens.size()) || engine->state_fingerprint() != before)
                    throw std::runtime_error("RAM restore did not recover the first session's effective state");
                // Validation hashes the whole KV prefix. Exclude it from the
                // user-visible latency of a resume that does not hash state.
                resume_start += std::chrono::steady_clock::now() - check_start;
                std::cout << "RAM restore: " << reused << " reused, 0 reread in " << restore_seconds << " s\n";
            }
            if (!suffix.empty()) {
                auto extended = tokens;
                extended.insert(extended.end(), suffix.begin(), suffix.end());
                const auto begin = std::chrono::steady_clock::now();
                const auto output = engine->prefill_reusing(extended, reused, images);
                if (reused != static_cast<int64_t>(tokens.size())) throw std::runtime_error("did not reuse the live prefix");
                write_logits(out, output);
                std::cout << "Incremental Prefill: " << reused << " reused, " << suffix.size() << " new in " << elapsed(begin) << " s\n";
            }
            if (command.reject_first && !follow.empty()) {
                const auto check_start = std::chrono::steady_clock::now();
                const auto before = engine->state_fingerprint();
                const auto width = std::min<size_t>(command.width, follow.size());
                engine->verify(std::span(follow).first(width));
                engine->commit(0);
                if (engine->state_fingerprint() != before) throw std::runtime_error("rejection changed effective state");
                resume_start += std::chrono::steady_clock::now() - check_start;
                std::cout << "Rejected first window (" << width << " tokens); effective state unchanged\n";
            }
            double decode_seconds = 0;
            constexpr auto max_window = strata::runtime::InferenceEngine::max_window;
            std::array<double, max_window+1> steady_seconds{};
            std::array<size_t, max_window+1> seen{};
            size_t round = 0;
            for (size_t pos = 0; pos < follow.size(); ++round) {
                const auto requested = command.window_cycle ? 1 + round % max_window : static_cast<size_t>(command.width);
                const auto width = std::min(requested, follow.size()-pos);
                const auto keep = std::min<size_t>(command.keep, width);
                const auto window_start = std::chrono::steady_clock::now();
                const auto next = width == 1 ? engine->decode(follow[pos]) : engine->verify(std::span(follow).subspan(pos, width));
                if (width > 1) engine->commit(keep);
                const auto window_seconds = elapsed(window_start);
                decode_seconds += window_seconds;
                if (seen[width]++) steady_seconds[width] += window_seconds;
                write_logits(out, next.first(keep * (next.size() / width)));
                if (pos == 0 && (!command.restore.empty() || !interleave.empty()))
                    std::cout << "Restore to first fixed Window output: " << elapsed(resume_start) << " s\n";
                pos += keep;
            }
            if (command.window_cycle) {
                for (int t = 1; t <= max_window; ++t) if (seen[t] > 1)
                    std::cout << "Fixed Window cost: T=" << t << " rounds=" << seen[t]-1
                              << " mean_ms=" << 1000*steady_seconds[t]/(seen[t]-1) << '\n';
            } else if (!follow.empty()) {
                std::cout << (command.config.graph ? "Graph" : "Eager") << " T=" << command.width << " fixed-token Window: " << follow.size() << " tokens in "
                          << decode_seconds << " s (" << follow.size() / decode_seconds << " tok/s)\n";
            }
            if (command.fingerprint) std::cout << "Effective state: " << std::hex << engine->state_fingerprint() << std::dec << '\n';
        }
        if (command.config.diagnostics.kv_stats) engine->report_kv_stats();
        if (!command.save.empty() && !check_resume) {
            const auto start = std::chrono::steady_clock::now();
            const auto bytes = engine->save_session(command.save);
            std::cout << "SSD save: " << bytes << " bytes in " << elapsed(start) << " s\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "strata: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
