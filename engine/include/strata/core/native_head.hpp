#pragma once

#include "strata/ops/matrix.hpp"
#include "strata/core/pinned.hpp"
#include <memory>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

// Owns unchanged GGUF output blocks and a single-row activation scratch.
// Graphs borrow these addresses; destroy and drain them before this owner.
class NativeHead {
public:
    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    struct Prepared {
        std::vector<uint8_t> rows, split;
        int n_in = 0, n_out = 0, type = -1;
    };
    static bool prepare(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, Prepared& out, std::string& err);
    bool upload(const Prepared& weights, std::string& err);
    bool load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err);
    void unload();
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    uint64_t weight_bytes() const { return bytes_; }
    bool loaded() const { return weights_ != nullptr; }
    const void* weights() const { return weights_; }
    int type() const { return type_; }
    size_t row_bytes() const { return n_out_ > 0 ? bytes_ / n_out_ : 0; }
    ops::QuantWeightRows projection_weights() const {
        return {weights_, type_, n_out_, n_in_, row_bytes(),
                split_copy_ ? ops::WeightLayout::gguf_with_q8_split : ops::WeightLayout::gguf_rows, split_copy_};
    }

private:
    void* weights_ = nullptr;
    void* split_ = nullptr;
    const int8_t* split_copy_ = nullptr;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
};

// The immutable embedding table lives in mapped pinned memory. Only selected
// rows cross PCIe, so it does not displace resident experts or sequence storage.
class NativeEmbed {
public:
    NativeEmbed() = default;
    ~NativeEmbed();
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    struct Prepared {
        std::unique_ptr<PinnedArena> data;
        size_t row = 0;
        uint64_t bytes = 0;
        int64_t n_embd = 0;
        int type = -1;
    };
    static bool prepare(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, Prepared& out, std::string& err);
    bool bind(Prepared& table, std::string& err);
    bool load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err);
    void gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const;
    void gather_one(int64_t token, float* out, void* stream) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }

private:
    Prepared owned_;
    PinnedArena* host_ = nullptr;
    const void* dev_ = nullptr;
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0;
    int type_ = -1;
};

}  // namespace strata::core
