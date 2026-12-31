#pragma once

#include <algorithm>
#include <array>

namespace strata::spec {

// MI50, Qwen4 with resident experts. All seven proposals are already
// available when we choose a width. Amortize one draft over each round.
class DraftWindow {
public:
    static constexpr int max_drafts = 7;
    std::array<float, max_drafts> probabilities{};

    int choose(int cap) const {
        // Milliseconds: 8K fixed replay plus 2.4 ms for the draft.
        constexpr float cost[] = {14.5f, 16.7f, 20.2f, 23.1f, 25.8f, 29.2f, 32.3f, 34.7f};
        float survival = 1, expected = 1, best = 1 / cost[0];
        int width = 1;
        for (int i = 1; i < cap; ++i) {
            const float p = probabilities[i-1];
            if (!(p > 0 && p <= 1)) break;
            const auto& bin = bins[index(p)];
            // Give the selector a 16-observation prior in each confidence bin.
            survival *= (16*p + bin.accepted) / (16 + bin.tried);
            expected += survival;
            if (expected / cost[i] > best) {
                best = expected / cost[i];
                width = i + 1;
            }
        }
        return width;
    }

    void observe(int width, int kept) {
        // Beyond the first rejection we never tested the conditional proposal.
        for (int i = 1; i <= kept && i < width; ++i) {
            auto& bin = bins[index(probabilities[i-1])];
            ++bin.tried;
            if (i < kept) ++bin.accepted;
        }
    }

private:
    struct Bin { int tried = 0, accepted = 0; };
    std::array<Bin, 10> bins{};
    static int index(float p) { return std::min(9, int(p*10)); }
};

}  // namespace strata::spec
