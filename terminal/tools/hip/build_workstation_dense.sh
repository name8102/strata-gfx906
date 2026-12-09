#!/usr/bin/env bash
# Build separate GDN-QKV and uniform Prefill accumulator executables. No GPU run.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 NEW-DIRECTORY EXISTING-WORKSTATION-CMAKE-CACHE" >&2
    exit 2
fi
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
out=$(realpath -m "$1")
cache=$(realpath "$2")
val() { sed -n "s/^$1:[^=]*=//p" "$cache"; }
cmake=$(val CMAKE_COMMAND)
ninja=$(val CMAKE_MAKE_PROGRAM)
cxx=$(val CMAKE_CXX_COMPILER)
hipcxx=$(val CMAKE_HIP_COMPILER)
rocm=$(val CMAKE_HIP_COMPILER_ROCM_ROOT)
for exe in "$cmake" "$ninja" "$cxx" "$hipcxx"; do test -x "$exe"; done
test -d "$rocm/lib/cmake/rocblas"
mkdir "$out"
mkdir "$out/src"
commit=$(git -C "$repo" rev-parse HEAD)
git -C "$repo" archive "$commit" engine terminal/tools/hip | tar -x -C "$out/src"
printf '%s\n' "$commit" > "$out/source-commit"
export PATH="$(dirname "$ninja"):$(dirname "$cxx"):$rocm/bin:$PATH"
nice -n 15 "$cmake" -S "$out/src/engine" -B "$out/build" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_HIP_COMPILER="$hipcxx" -DCMAKE_CXX_COMPILER="$cxx" \
    -DCMAKE_PREFIX_PATH="$rocm" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$rocm" \
    -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_BUILD_TESTS=ON > "$out/configure.log" 2>&1
nice -n 15 "$cmake" --build "$out/build" --parallel 2 --target strata replay_rocblas tune_rocblas \
    gemm_dequant_side_parity rocblas_tuning_layout_test > "$out/build-qkv.log" 2>&1
cp "$out/build/strata" "$out/strata-qkv-f32"
source=engine/src/executor/prefill/chunk_major.cpp
old='ops::Projection gemm(gemm_binding);'
new='ops::Projection gemm(gemm_binding, ops::Accumulator::f32);'
[[ $(grep -Fc "$old" "$out/src/$source") == 1 ]]
sed -i "s/$old/$new/" "$out/src/$source"
diff -u --label "a/$source" --label "b/$source" \
    <(git -C "$repo" show "$commit:$source") "$out/src/$source" > "$out/uniform-prefill.patch" || [[ $? == 1 ]]
nice -n 15 "$cmake" --build "$out/build" --parallel 2 --target strata > "$out/build-uniform.log" 2>&1
cp "$out/build/strata" "$out/strata-uniform-f32"
(cd "$out" && sha256sum strata-{qkv,uniform}-f32 build/{replay_rocblas,tune_rocblas}) > "$out/binaries.sha256"
"$(dirname "$cmake")/ctest" --test-dir "$out/build" -R '^rocblas_tuning_layout$' --output-on-failure > "$out/cpu-tests.log"
printf '%s\n' "$out"
