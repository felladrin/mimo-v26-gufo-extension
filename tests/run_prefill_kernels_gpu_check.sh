#!/bin/sh
# The prefill kernels of mimo.cu on the GPU (HIP) inside gufo-runtime with /dev/kfd and /dev/dri: builds
# prefill_kernels_gpu_check in the standalone driver's project (proto/CMakeLists.txt, the vendored ggml with HIP for
# gfx1151) and runs it.
# Usage: run_prefill_kernels_gpu_check.sh [BUILD_DIR]   (a proto/ build directory to reuse; default: a new one, which takes minutes)
# GPU use: under 1 GiB; the CPU reference runs on 16 threads.
set -e
SDK=/lib/gufo/sdk
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
CMAKE=$(sed -n 's/.*"cmake" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
NINJA=$(ls /nix/store/*-ninja-*/bin/ninja | head -1)
DL=$(grep -o "GUFO_SDK_HIP_DEVICE_LIB_PATH \"[^\"]*" $SDK/profile.cmake | cut -d\" -f2)
export HIP_DEVICE_LIB_PATH="$DL"
B=${1:-$(mktemp -d)}
if [ ! -f "$B/build.ninja" ]; then
  "$CMAKE" -C $SDK/profile.cmake -DCMAKE_HIP_FLAGS="--rocm-device-lib-path=$DL" -S "$E/proto" -B "$B" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release \
    > "$B/configure.log" 2>&1 || { tail -20 "$B/configure.log"; exit 1; }
fi
"$CMAKE" --build "$B" -j ${JOBS:-8} --target prefill_kernels_gpu_check > "$B/prefill_kernels_gpu_check.log" 2>&1 \
  || { grep -E "error" "$B/prefill_kernels_gpu_check.log" | head; exit 1; }
"$B/prefill_kernels_gpu_check"
