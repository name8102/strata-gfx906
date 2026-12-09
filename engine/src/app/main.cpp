#include "strata/runtime/engine.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

constexpr auto usage =
    "Usage: strata-runtime --pack DIR --native GGUF --ple-gguf GGUF --expert-profile FILE\n"
    "                      [--max-context CELLS] [--tokens-file FILE --logits-file FILE [--follow-file FILE]]\n"
    "                      [--window-width 1..8] [--commit-prefix 1..8] [--reject-first] [--state-fingerprint] [--eager]\n"
    "                      [--tokens-file FILE --max-new N [--draft-model PACK --draft-conf P --draft-tap STYLE]]\n"
    "Read whitespace-separated token IDs. Generate greedy tokens, or write committed fixed-token logits as FP32.\n";

struct Command {
    strata::runtime::EngineConfig config;
    std::string tokens;
    std::string logits;
    std::string follow;
    int width = 0;
    int max_new = 0;
    double draft_confidence = 0.55;
    int keep = strata::runtime::InferenceEngine::max_window;
    bool reject_first = false;
    bool fingerprint = false;
};

std::vector<int32_t> read_tokens(const std::string& file) {
    std::ifstream input(file);
    std::vector<int32_t> tokens;
    int32_t token;
    while (input >> token) tokens.push_back(token);
    if (!input.eof() || tokens.empty()) throw std::runtime_error("cannot read token IDs: " + file);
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
        else if (option == "--tokens-file") command.tokens = value();
        else if (option == "--logits-file") command.logits = value();
        else if (option == "--follow-file") command.follow = value();
        else if (option == "--draft-model") config.draft_model = value();
        else if (option == "--draft-tap") {
            const auto text = value();
            if (text == "block-input") config.draft_block_input = true;
            else if (text == "output") config.draft_block_input = false;
            else throw std::invalid_argument("invalid --draft-tap value");
        } else if (option == "--draft-conf") {
            const auto text = value();
            const auto [end, err] = std::from_chars(text.data(), text.data()+text.size(), command.draft_confidence);
            if (err != std::errc{} || end != text.data()+text.size() || !std::isfinite(command.draft_confidence) ||
                command.draft_confidence < 0 || command.draft_confidence > 1)
                throw std::invalid_argument("invalid --draft-conf value");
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
        } else if (option == "--reject-first") command.reject_first = true;
        else if (option == "--eager") config.graph = false;
        else if (option == "--state-fingerprint") command.fingerprint = true;
        else if (option == "--max-context") {
            const auto text = value();
            const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), config.context_cells);
            if (err != std::errc{} || end != text.data() + text.size())
                throw std::invalid_argument("invalid --max-context value");
        } else {
            throw std::invalid_argument("unknown option: " + std::string(option));
        }
    }
    if (config.pack.empty() || config.model.empty() || config.ple.empty() || config.expert_profile.empty())
        throw std::invalid_argument("--pack, --native, --ple-gguf and --expert-profile are required");
    if (command.max_new > 0) {
        if (command.tokens.empty() || !command.logits.empty() || !command.follow.empty() || command.reject_first)
            throw std::invalid_argument("generation takes --tokens-file and no fixed-token replay options");
        if (!command.width) command.width = config.draft_model.empty() ? 1 : strata::runtime::InferenceEngine::max_window;
    } else {
        if (command.tokens.empty() != command.logits.empty() || (!command.follow.empty() && command.tokens.empty()))
            throw std::invalid_argument("--tokens-file and --logits-file must be used together for a fixed run");
        if (!config.draft_model.empty()) throw std::invalid_argument("--draft-model requires --max-new");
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
        std::cerr << "strata-runtime: " << error.what() << '\n' << usage;
        return 2;
    }
    try {
        const auto tokens = command.tokens.empty() ? std::vector<int32_t>{} : read_tokens(command.tokens);
        const auto follow = command.follow.empty() ? std::vector<int32_t>{} : read_tokens(command.follow);
        if (tokens.size() + follow.size() + command.max_new > static_cast<uint64_t>(command.config.context_cells))
            throw std::runtime_error("prompt and continuation do not fit the selected context");
        const auto engine = strata::runtime::EngineBuilder::build(command.config);
        const auto& info = engine->load_info();
        std::cout << "Loaded Qwen4 on " << info.device << ": " << info.layers << " bound layers, "
                  << info.dense_bytes << " device weight bytes, " << info.ple_rows << " PLE table rows, "
                  << info.resident_experts << '/' << info.total_experts << " resident experts\n"
                  << "Planned INT8 sequence storage: " << info.context_cells << " cells, "
                  << info.sequence_bytes << " bytes\n";
        if (command.max_new) {
            const auto generation = engine->generate(tokens, command.max_new, command.width, command.draft_confidence);
            std::cout << "Generated tokens:";
            for (const auto token : generation.tokens) std::cout << ' ' << token;
            std::cout << "\nPrompt with first Window and draft context: " << tokens.size() << " tokens in "
                      << generation.prefill_seconds << " s\nGenerated " << generation.tokens.size() << " tokens in "
                      << generation.decode_seconds << " s (" << generation.tokens.size()/generation.decode_seconds
                      << " tok/s), " << generation.windows << " windows\n";
            if (!command.config.draft_model.empty()) {
                const auto rate = generation.proposed ? 100.0*generation.accepted/generation.proposed : 0.0;
                std::cout << "DFlash2 accepted " << generation.accepted << '/' << generation.proposed
                          << " proposed tokens (" << rate << "%)\n";
            }
            if (command.fingerprint) std::cout << "Effective state: " << std::hex << engine->state_fingerprint() << '\n';
        } else if (!tokens.empty()) {
            const auto start = std::chrono::steady_clock::now();
            const auto logits = engine->prefill(tokens);
            const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::ofstream out(command.logits, std::ios::binary);
            write_logits(out, logits);
            std::cout << "Prefill with workspace loan and final head: " << tokens.size() << " tokens in " << seconds
                      << " s (" << tokens.size() / seconds << " tok/s); " << logits.size() << " logits\n";
            if (command.reject_first && !follow.empty()) {
                const auto before = engine->state_fingerprint();
                const auto width = std::min<size_t>(command.width, follow.size());
                engine->verify(std::span(follow).first(width));
                engine->commit(0);
                if (engine->state_fingerprint() != before) throw std::runtime_error("rejection changed effective state");
                std::cout << "Rejected first window (" << width << " tokens); effective state unchanged\n";
            }
            double decode_seconds = 0;
            for (size_t pos = 0; pos < follow.size();) {
                const auto width = std::min<size_t>(command.width, follow.size()-pos);
                const auto keep = std::min<size_t>(command.keep, width);
                const auto window_start = std::chrono::steady_clock::now();
                const auto next = width == 1 ? engine->decode(follow[pos]) : engine->verify(std::span(follow).subspan(pos, width));
                if (width > 1) engine->commit(keep);
                decode_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - window_start).count();
                write_logits(out, next.first(keep * logits.size()));
                pos += keep;
            }
            if (!follow.empty()) std::cout << (command.config.graph ? "Graph" : "Eager") << " T=" << command.width << " fixed-token Window: " << follow.size() << " tokens in "
                                           << decode_seconds << " s (" << follow.size() / decode_seconds << " tok/s)\n";
            if (command.fingerprint) std::cout << "Effective state: " << std::hex << engine->state_fingerprint() << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "strata-runtime: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
