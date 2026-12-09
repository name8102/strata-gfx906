# Strata Workstation

This development branch targets Qwen4-35B-A3B (`q4_lite`) on one AMD Instinct MI50. Its source baseline is `043f05566`, with the FP32 Prefill Router correction enabled. The [architecture decision](docs/WORKSTATION-ARCHITECTURE.md) defines the migration scope. This branch does not replace the production package or service.

## Development build

Use the Workstation ROCm environment with gfx906 device libraries, rocBLAS, and hipBLAS. Configure a new build directory:

```sh
cmake -S engine -B build -G Ninja \
  -DSTRATA_BACKEND=hip -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DSTRATA_BUILD_TESTS=ON
cmake --build build --target strata
```

`strata` is the only inference executable in this build. Use it for fixed-token CLI checks or run it under the existing Python server with `--serve`. See [the Workstation run configuration and HTTP results](docs/workstation-results/http-runtime.md), including the independent CPU picture reader. The historical engine is available in Git and in the [archived Workstation checks](docs/WORKSTATION-NUMERICS.md), not as a second build target. The production model, fixtures, and reference outputs are not included in the repository. The community and T5810 builds and benchmarks are not Workstation acceptance results; see the [community branch](https://github.com/webzone/strata-gfx906/tree/gfx906) for its build and deployment instructions.
