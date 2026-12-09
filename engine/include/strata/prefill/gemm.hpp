#pragma once

#include "strata/ops/matrix.hpp"

#include <cstdint>
#include <string>

namespace strata::backend::hip { struct GemmBinding; }

namespace strata::prefill {

// Batched projection X W^T. The caller owns the compute stream; the operator
// owns conversion buffers and can borrow the two GGUF dequantization slots.
class Gemm {
public:
    explicit Gemm(backend::hip::GemmBinding* binding = nullptr,
                  ops::Accumulator half_output_accumulator = ops::Accumulator::f16)
        : rocblas_state_(binding), half_output_accumulator_(half_output_accumulator) {}
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    bool init(void* stream, int64_t scratch_elems, std::string& err);
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, std::string& err);

    // Each slot is released by its last reader and published by its producer.
    // A null second slot gives the serial dequantizer used by parity tests.
    bool set_dequant_side(uint16_t* scratch2, std::string& err);

    void project(ops::F16Rows x, ops::GgufRows weight, ops::F16Output y);
    void project(ops::F16Rows x, ops::GgufRows weight, ops::F32Output y);
    void project(ops::F16Rows x, ops::BF16Rows weight, ops::F32Output y,
                 ops::FloatProjection result = ops::FloatProjection::allow_half_intermediate);
    void project(ops::BF16Rows x, ops::BF16Rows weight, ops::F32Output y,
                 ops::FloatProjection result = ops::FloatProjection::allow_half_intermediate);
    void trace_layer(int64_t layer);

    // Fused model callers can share the conversion without materializing a
    // full FP32 result. For the pair, alpha starts at 0 and beta at 2*N in a
    // row of pitch 4*N half elements.
    bool bf16_pair_f16_out(const uint16_t* x, const uint16_t* a, const uint16_t* b, uint16_t* y,
                           int64_t t, int64_t n, int64_t k);
    bool hc_up_fp16_out(const uint16_t* x, const uint16_t* w, uint16_t* y,
                        int64_t t, int64_t d, int64_t lr, int64_t ldc);

    void bf16(const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy = 0,
              float beta = 0.0f, int64_t ldx = 0, bool x_f16 = false, bool keep_f32 = false);
    void f16(const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy = 0,
             float beta = 0.0f);
    void native(const uint16_t* x, int ggml_type, const void* blocks, float* y, int64_t t, int64_t n, int64_t k,
                int64_t ldy = 0, float beta = 0.0f);
    void native_f16_out(const uint16_t* x, int ggml_type, const void* blocks, uint16_t* y,
                        int64_t t, int64_t n, int64_t k, int64_t ldc = 0);

    static constexpr bool hc_fp16_enabled() { return true; }
    static constexpr bool bf16_converts_x() { return false; }
    static constexpr bool f16_raw_capable() { return true; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }

private:
    void acquire_primary_scratch();
    void release_primary_scratch();
    template <typename Consume>
    void dequant_rows(int type, const void* blocks, int64_t columns, int64_t inner, Consume consume);
    bool hc_up_fp16_inputs(const uint16_t*& x, const uint16_t*& w, int64_t t, int64_t d, int64_t lr);
    void hc_fp16_out(const uint16_t* x, const uint16_t* w, uint16_t* y, int64_t t, int64_t n, int64_t k,
                     int64_t ldc, bool half_accumulator);
    void f16_impl(const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy,
                  float beta, bool keep_f32 = false);
    void f16_raw_impl(const uint16_t* x, const uint16_t* w, uint16_t* y, int64_t t, int64_t n, int64_t k, int64_t ldc);

    void* handle_ = nullptr;
    void* stream_ = nullptr;
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    bool external_ = false;
    uint16_t* side_scratch_ = nullptr;
    void* side_stream_ = nullptr;
    void* side_ready_[2] = {};
    void* side_free_[2] = {};
    int side_cur_ = 0;
    uint16_t* tc_w_ = nullptr;
    int64_t tc_w_elems_ = 0;
    uint16_t* tc_x_ = nullptr;
    int64_t tc_x_elems_ = 0;
    backend::hip::GemmBinding* rocblas_state_;
    ops::Accumulator half_output_accumulator_;
};

}  // namespace strata::prefill
