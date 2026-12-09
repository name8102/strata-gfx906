#pragma once

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace strata::prefill::rocblas_backend {

struct Tuning;

// The product is X W^T with compact FP16 operands and beta=0.
// The output pitch is in elements of the result type, even when half rows alias a float buffer.
struct Product {
    const uint16_t* x;
    const uint16_t* weight;
    void* output;
    int64_t tokens, columns, inner, output_pitch;
    bool half_accumulator;
};

Tuning* create(hipStream_t stream);
void destroy(Tuning* tuning);
bool try_launch(Tuning* tuning, hipStream_t stream, const Product& product);
void record_default(hipStream_t stream, const Product& product, bool f32_output = false);

}  // namespace strata::prefill::rocblas_backend
