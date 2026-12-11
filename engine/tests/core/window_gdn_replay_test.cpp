// No device required. Verify that every possible partition of one replay
// bank uses the same inputs at projection and commit, including the last layer.
#include "strata/model/qwen4/window.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace strata::model::qwen4;

int main() {
    constexpr auto g = strata::core::kCompiledGeometry;
    constexpr int T = kWindowWidth;
    const auto rows = T*g.n_gdn_layers();
    std::vector<float> qkv(rows*g.ssm_conv_channels), conv(qkv.size());
    std::vector<float> gate(rows*g.ssm_v_heads), beta(gate.size());
    WindowReplay bank{qkv.data(), conv.data(), gate.data(), beta.data(), nullptr, nullptr, nullptr, nullptr};
    int tested = 0;
    for (int total = 1; total <= T; ++total) {
        for (int mask = 0; mask < (1 << (total-1)); ++mask) {
            int first = 0;
            for (int end = 1; end <= total; ++end) {
                if (end != total && !(mask & (1 << (end-1)))) continue;
                float key, snapshot;
                int32_t position, ple_keep, keep;
                WindowReplay lane{nullptr, nullptr, nullptr, nullptr, &key, &snapshot, &position, &ple_keep};
                lane.bind_gdn_slice(bank, first, end-first, g);
                if (lane.index_keys != &key || lane.ple_snapshots != &snapshot ||
                    lane.positions != &position || lane.ple_keep != &ple_keep) return 1;
                WindowRows row{};
                row.keep = &keep;
                row.width = end-first;
                for (int layer = 0; layer < g.n_gdn_layers(); ++layer) {
                    const auto x = lane.gdn_rows(row, layer, g);
                    const auto offset = layer*T + first;
                    if (x.wide_a != qkv.data() + offset*g.ssm_conv_channels ||
                        x.wide_b != conv.data() + offset*g.ssm_conv_channels ||
                        x.gate != gate.data() + offset*g.ssm_v_heads ||
                        x.beta != beta.data() + offset*g.ssm_v_heads ||
                        x.keep != &keep || x.width != end-first) return 1;
                }
                first = end;
            }
            ++tested;
        }
    }
    const int invalid[][2] = {{-1, 1}, {0, 0}, {4, 5}, {T, 1}, {0, 2*T}};
    for (const auto& range : invalid) {
        WindowReplay lane{};
        try {
            lane.bind_gdn_slice(bank, range[0], range[1], g);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    std::printf("GDN replay: %d partitions, %lld layers, invalid slices rejected\n", tested,
                (long long) g.n_gdn_layers());
}
