#pragma once

#include "strata/ops/matrix.hpp"
#include "strata/ops/quantized_rows.hpp"

#include <cstdint>
#include <string>

namespace strata::backend::hip { struct GemmBinding; }

namespace strata::ops {

// Small X W^T products with FP32 output. BF16 GEMV accumulates in FP32.
// MMVQ accumulates integer block dots in INT32 and scaled products in FP32.
// The caller supplies the activation image; project never quantizes it.
void project(Q8Rows x, QuantWeightRows weight, F32Output y, void* stream);
void project(F32Rows x, BF16Rows weight, F32Output y, void* stream);
void quantize_for_projection(F32Rows x, Q8Output y, void* stream);

// Batched X W^T. The caller owns the compute stream; the operator
// owns conversion buffers and can borrow the two GGUF dequantization slots.
class Projection {
public:
    explicit Projection(backend::hip::GemmBinding* binding = nullptr,
                  Accumulator half_output_accumulator = Accumulator::f16)
        : rocblas_state_(binding), half_output_accumulator_(half_output_accumulator) {}
    ~Projection();
    Projection(const Projection&) = delete;
    Projection& operator=(const Projection&) = delete;

    bool init(void* stream, int64_t scratch_elems, std::string& err);
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, std::string& err);

    // Each slot is released by its last reader and published by its producer.
    // A null second slot gives the serial dequantizer used by parity tests.
    bool set_dequant_side(uint16_t* scratch2, std::string& err);

    void project(F16Rows x, QuantWeightRows weight, F16Output y);
    void project(F16Rows x, QuantWeightRows weight, F16Output y, Accumulator accumulator);
    void project(F16Rows x, QuantWeightRows weight, F32Output y);
    void project(F16Rows x, BF16Rows weight, F32Output y,
                 FloatProjection result = FloatProjection::allow_half_intermediate);
    void project(BF16Rows x, BF16Rows weight, F32Output y,
                 FloatProjection result = FloatProjection::allow_half_intermediate);
    void trace_layer(int64_t layer);

    // Fused model callers can share the conversion without materializing a
    // full FP32 result. For the pair, alpha starts at 0 and beta at 2*N in a
    // row of pitch 4*N half elements.
    bool bf16_pair_f16_out(const uint16_t* x, const uint16_t* a, const uint16_t* b, uint16_t* y,
                           int64_t t, int64_t n, int64_t k);
    bool hc_up_fp16_out(const uint16_t* x, const uint16_t* w, uint16_t* y,
                        int64_t t, int64_t d, int64_t lr, int64_t ldc);
    // Four contiguous FP32 inject logits per token, rounded through FP16.
    void hc_inject(const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t k, bool x_f16);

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
    void native_f16_out(const uint16_t* x, int ggml_type, const void* blocks, uint16_t* y,
                        int64_t t, int64_t n, int64_t k, int64_t ldc, Accumulator accumulator);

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
    Accumulator half_output_accumulator_;
};

}  // namespace strata::ops
