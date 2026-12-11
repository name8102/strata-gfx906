#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace strata::core {
class WeightTable;

// Owns native GGUF projections and their Q8 activation scratch. WeightRefs
// borrow storage; drain and destroy all graphs before releasing this owner.
class NativeDense {
public:
    NativeDense() = default;
    ~NativeDense();
    NativeDense(const NativeDense&) = delete;
    NativeDense& operator=(const NativeDense&) = delete;
    struct Prepared {
        struct Matrix {
            std::string name;
            int type;
            bool inplace_packed;
            std::vector<uint8_t> data, packed;
        };
        std::vector<Matrix> matrices;
    };
    static bool prepare(const std::vector<std::string>& shards, const WeightTable& table, Prepared& prepared,
                        std::string& error, bool include_ple_key = false);
    bool upload(const Prepared& prepared, WeightTable& table, std::string& error);
    bool load(const std::vector<std::string>& shards, WeightTable& table, std::string& error,
              bool include_ple_key = false);
    void release();
    static bool served_names(const std::vector<std::string>& shards, bool include_ple_key,
                             std::set<std::string>& out, std::string& error);
    // A compatibility-BF16 PLE key stays in the canonical store, not the native override.
    static bool keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip, std::string& error);
    uint64_t weight_bytes() const { return bytes_; }
    uint64_t allocated_bytes() const { return allocated_; }
    size_t tensor_count() const { return weights_.size() - packed_keys_.size(); }

private:
    std::vector<void*> weights_;
    std::vector<const void*> packed_keys_;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;
    uint64_t allocated_ = 0;
};
}  // namespace strata::core
