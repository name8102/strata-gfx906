#pragma once

#include "strata/backend/hip/gemm_config.hpp"
#include "strata/ops/matrix.hpp"

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#include <memory>

namespace strata::prefill::rocblas_tuning { class Table; }

namespace strata::backend::hip {

struct GemmBinding;

// X W^T with beta=0. The output format is distinct from the accumulation format.
template<class Output>
struct Projection {
    ops::F16Rows x;
    ops::F16Rows weight;
    Output y;
    ops::Accumulator accumulator;
};

using HalfProjection = Projection<ops::F16Output>;
using FloatProjection = Projection<ops::F32Output>;

using GemmTuning = std::shared_ptr<const prefill::rocblas_tuning::Table>;
GemmBinding* bind_gemm(hipStream_t stream, const GemmConfig* config, GemmTuning* retained = nullptr);
void destroy_gemm(GemmBinding* binding);
void set_gemm_layer(GemmBinding* binding, int64_t layer);
void launch_half(GemmBinding* binding, hipblasHandle_t handle, hipStream_t stream,
                 const HalfProjection& product, bool allow_solution = true);
void record_default(GemmBinding* binding, hipStream_t stream, const FloatProjection& product);

}  // namespace strata::backend::hip
