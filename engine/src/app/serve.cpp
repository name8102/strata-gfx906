#include "serve.hpp"
#include "vision_input.hpp"

#include "strata/runtime/engine.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>

namespace strata::app {
namespace {
using Clock = std::chrono::steady_clock;
using runtime::Generation;

// Only the main thread owns the engine. The pipe reader can cancel a queued
// GEN as well as a running one. STOP after DONE cannot reach the next GEN.
struct Line {
    std::string text;
    std::shared_ptr<std::atomic<bool>> cancel;
};

struct Input {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Line> lines;
    bool eof = false;

    void read() {
        std::shared_ptr<std::atomic<bool>> cancel;
        std::string buffer;
        size_t scanned = 0;
        char bytes[65536];
        for (;;) {
            const auto count = ::read(STDIN_FILENO, bytes, sizeof(bytes));
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) break;
            buffer.append(bytes, count);
            size_t begin = 0;
            for (;;) {
                const auto end = buffer.find('\n', scanned);
                if (end == std::string::npos) break;
                auto text = buffer.substr(begin, end-begin);
                begin = scanned = end+1;
                if (!text.empty() && text.back() == '\r') text.pop_back();
                if (text == "STOP") {
                    if (cancel) cancel->store(true);
                    continue;
                }
                if (text.empty()) continue;
                if (text.starts_with("GEN ") || text.starts_with("GENI ")) cancel = std::make_shared<std::atomic<bool>>(false);
                const bool quit = text == "QUIT";
                {
                    std::lock_guard lock(mutex);
                    lines.push_back({std::move(text), cancel});
                }
                ready.notify_one();
                if (quit) return;
            }
            scanned = buffer.size()-begin;
            buffer.erase(0, begin);
        }
        {
            std::lock_guard lock(mutex);
            eof = true;
        }
        ready.notify_one();
    }

    bool next(Line& out) {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return eof || !lines.empty(); });
        if (lines.empty()) return false;
        out = std::move(lines.front());
        lines.pop_front();
        return true;
    }
};

template <class T>
T number(std::string_view s, int base = 10) {
    T result{};
    const auto [end, ec] = [&] {
        if constexpr (std::is_floating_point_v<T>) return std::from_chars(s.data(), s.data()+s.size(), result);
        else return std::from_chars(s.data(), s.data()+s.size(), result, base);
    }();
    if (ec != std::errc{} || end != s.data()+s.size()) throw std::invalid_argument("invalid GEN number");
    if constexpr (std::is_floating_point_v<T>)
        if (!std::isfinite(result)) throw std::invalid_argument("non-finite GEN number");
    return result;
}

std::string_view take(std::string_view& rest, char delimiter) {
    const auto end = rest.find(delimiter);
    const auto word = rest.substr(0, end);
    rest.remove_prefix(end == rest.npos ? rest.size() : end+1);
    return word;
}

struct Request {
    std::vector<int32_t> ids;
    std::vector<uint64_t> image_keys;
    std::string embeddings;
    int max_new;
    bool checkpoint = true;
    kernels::SamplerParams sampling;
};

Request parse(std::string_view line, int64_t context, bool vision) {
    Request r;
    r.max_new = number<int>(take(line, ' '));
    if (r.max_new <= 0 || r.max_new >= context) throw std::invalid_argument("invalid output budget");
    auto& s = r.sampling;
    s.temperature = 0;
    s.top_p = 1;
    while (line.find(' ') != line.npos) {
        auto word = take(line, ' ');
        if (vision && word.find('=') == word.npos) { r.embeddings = word; break; }
        const auto key = take(word, '=');
        if (key == "temperature") s.temperature = number<float>(word);
        else if (key == "top_p") s.top_p = number<float>(word);
        else if (key == "top_k") s.top_k = number<int>(word);
        else if (key == "min_p") s.min_p = number<float>(word);
        else if (key == "penalty_repeat") s.penalty_repeat = number<float>(word);
        else if (key == "penalty_freq") s.penalty_freq = number<float>(word);
        else if (key == "penalty_present") s.penalty_present = number<float>(word);
        else if (key == "penalty_last_n") s.penalty_last_n = number<int>(word);
        else if (key == "seed") s.seed = number<uint64_t>(word);
        else if (key == "ckpt" && word == "0") r.checkpoint = false;
        else if (vision && key == "img_keys") {
            if (!r.image_keys.empty()) throw std::invalid_argument("repeated image keys");
            do {
                const auto comma = word.find(',');
                r.image_keys.push_back(number<uint64_t>(take(word, ','), 16));
                if (comma == word.npos) break;
            } while (true);
        }
        else throw std::invalid_argument("unsupported GEN option");
    }
    if (vision && r.embeddings.empty()) throw std::invalid_argument("missing image embeddings path");
    if (s.temperature < 0 || s.top_p < 0 || s.top_p > 1 || s.min_p < 0 || s.min_p > 1 ||
        s.top_k < 0 || s.penalty_repeat <= 0 || s.penalty_last_n < 0)
        throw std::invalid_argument("invalid sampling settings");
    if (s.temperature > 0 && s.seed == 0) s.seed = std::random_device{}();
    do {
        if (r.ids.size() >= static_cast<uint64_t>(context-r.max_new))
            throw std::invalid_argument("prompt and output exceed context capacity");
        const auto comma = line.find(',');
        r.ids.push_back(number<int32_t>(take(line, ',')));
        if (comma == line.npos) break;
    } while (true);
    return r;
}

std::string protocol_error(const std::exception& error) {
    std::string text(error.what());
    std::replace_if(text.begin(), text.end(), [](char c) { return c == '\r' || c == '\n'; }, ' ');
    return text;
}

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
}  // namespace

int serve(const runtime::EngineConfig& config, int width, double draft_confidence, const std::string& dump_logits) {
    if (config.context_cells < 2 || config.context_cells > 524288 || config.resident_kv_cells > config.context_cells)
        throw std::invalid_argument("invalid context capacity");
    runtime::ModelResidency residency(config);
    const auto load = [&]() -> runtime::InferenceEngine& {
        const bool already_resident = residency.resident();
        auto& engine = residency.load(width);
        if (!already_resident) {
            const auto& info = engine.load_info();
            std::cout << "INFO expert_slots=" << info.resident_experts << " expert_total=" << info.total_experts << '\n';
        }
        return engine;
    };
    auto input = std::make_shared<Input>();
    std::thread reader([input] { input->read(); });
    std::cout << "INFO engine=workstation kv=int8 images=1\nREADY " << config.context_cells << " stop residency\n" << std::flush;
    size_t dump_index = 0;
    Line line;
    while (input->next(line) && line.text != "QUIT") {
        auto rest = std::string_view(line.text);
        const auto command = take(rest, ' ');
        try {
            if (command == "LOAD" && rest.empty()) {
                load();
                std::cout << "LOADED\n" << std::flush;
            } else if (command == "PARK" && rest.empty()) {
                residency.suspend();
                std::cout << "INFO expert_slots=0\nPARKED\n" << std::flush;
            } else if ((command == "GEN" || command == "GENI") && line.cancel) {
                const bool vision = command == "GENI";
                const auto request = parse(rest, config.context_cells, vision);
                if (line.cancel->load()) {
                    std::cout << "DONE 0 " << request.ids.size() << " 0 0 cancel 0 0 0 0 0 0 0 0 0 0\n" << std::flush;
                    continue;
                }
                auto& resident = load();
                const auto images = vision ? read_vision_input(request.embeddings, request.ids, resident.load_info().embedding_width, request.image_keys)
                                           : std::vector<model::qwen4::ImageInput>{};
                using std::cout;
                const auto start = Clock::now();
                auto last = start;
                int64_t resumed = 0;
                runtime::GenerationEvents events{
                    .cancelled = [&] { return line.cancel->load(); },
                    .resumed = [&](int64_t n) { resumed = n; last = Clock::now(); cout << "RESUME " << n << '\n' << std::flush; },
                    .prompt_progress = [&](int64_t n) {
                        cout << "PP " << n << ' ' << request.ids.size() << ' ' << ms(last) << ' '
                             << 1000.0*(n-resumed)/std::max(1.0, ms(start)) << '\n' << std::flush;
                        last = Clock::now();
                    },
                    .token = [&](int32_t id) { cout << "T " << id << '\n' << std::flush; },
                    .first_logits = {},
                };
                if (!dump_logits.empty()) events.first_logits = [&](std::span<const float> logits) {
                    std::ofstream file(dump_logits + "." + std::to_string(dump_index++), std::ios::binary);
                    if (!file.write(reinterpret_cast<const char*>(logits.data()), logits.size_bytes()))
                        throw std::runtime_error("cannot write first logits");
                };
                const auto& s = request.sampling;
                int64_t turn_prefix = 0, shared_prefix = 0;
                // Qwen4's template ends with its assistant header. Raw token
                // requests do not claim template turn boundaries.
                constexpr int32_t im_start = 248045;
                constexpr std::array<int32_t, 2> user_header{im_start, 846};
                if (request.checkpoint) {
                    const auto end = request.ids.rbegin() + std::min<size_t>(16, request.ids.size());
                    const auto last = std::find(request.ids.rbegin(), end, im_start);
                    if (last != end) turn_prefix = last.base()-request.ids.begin()-1;
                    // The template may emit several system messages (effort,
                    // tools, system instructions) before the first user.
                    const auto user = std::search(request.ids.begin(), request.ids.end(),
                                                  user_header.begin(), user_header.end());
                    if (user-request.ids.begin() < turn_prefix) shared_prefix = user-request.ids.begin();
                }
                const auto result = resident.generate(request.ids, request.max_new, width, draft_confidence, true, events,
                                                    s.temperature > 0 || s.penalty_last_n > 0 ? &s : nullptr,
                                                    turn_prefix, images, shared_prefix);
                const char* finish = result.finish == Generation::Finish::stop ? "stop" :
                                     result.finish == Generation::Finish::cancelled ? "cancel" : "length";
                cout << "DONE " << result.tokens.size() << ' ' << request.ids.size() << ' ' << result.prefill_seconds*1000
                     << ' ' << result.decode_seconds*1000 << ' ' << finish << ' ' << result.accepted << ' ' << result.proposed
                     << ' ' << result.reused << " 0 0 0 0 0 " << result.prompt_read << " 0\n" << std::flush;
            } else if ((command == "SAVE" || command == "RESTORE") && !rest.empty()) {
                const auto start = Clock::now();
                try {
                    if (command == "SAVE" && !residency.resident()) throw std::logic_error("no resident sequence to save");
                    auto& resident = load();
                    const auto size = command == "SAVE" ? resident.save_session(std::string(rest)) : resident.restore_session(std::string(rest));
                    std::cout << (command == "SAVE" ? "SAVED " : "RESTORED ") << resident.committed() << ' '
                              << size << ' ' << ms(start) << '\n' << std::flush;
                } catch (const std::exception& error) {
                    std::cout << "SERR io 0 " << protocol_error(error) << '\n' << std::flush;
                }
            } else {
                std::cout << "ERR unsupported Workstation engine command\n" << std::flush;
            }
        } catch (const std::exception& error) {
            std::cout << "ERR " << protocol_error(error) << '\n' << std::flush;
        }
    }
    reader.join();
    return 0;
}
}  // namespace strata::app
