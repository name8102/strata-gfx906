#include "strata/runtime/engine.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

constexpr auto usage =
    "Usage: strata-runtime --pack DIR --native GGUF --ple-gguf GGUF --expert-profile FILE\n"
    "                      [--max-context CELLS]\n"
    "Load and check a single-device Workstation model.\n";

strata::runtime::EngineConfig parse(int argc, char** argv) {
    strata::runtime::EngineConfig config;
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
    return config;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    strata::runtime::EngineConfig config;
    try {
        config = parse(argc, argv);
    } catch (const std::invalid_argument& error) {
        std::cerr << "strata-runtime: " << error.what() << '\n' << usage;
        return 2;
    }
    try {
        const auto engine = strata::runtime::EngineBuilder::build(config);
        const auto& info = engine->load_info();
        std::cout << "Loaded Qwen4 on " << info.device << ": " << info.layers << " bound layers, "
                  << info.dense_bytes << " device weight bytes, " << info.ple_rows << " PLE table rows, "
                  << info.resident_experts << '/' << info.total_experts << " resident experts\n"
                  << "Planned INT8 sequence storage: " << info.context_cells << " cells, "
                  << info.sequence_bytes << " bytes\n";
    } catch (const std::exception& error) {
        std::cerr << "strata-runtime: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
