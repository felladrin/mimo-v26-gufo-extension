#!/bin/sh
# Inside gufo-runtime: build the vendored ggml's CPU backend (static) for the CPU checks
# (run_vision_check.sh GGML_VENDORED_LIB). Usage: build_ggml_cpu.sh BUILD_DIR   (prints the library directory)
# GGML_CMAKE_ARGS (environment): extra ggml options, e.g. -DGGML_LLAMAFILE=ON to match a llama.cpp build.
set -e
B=$1
[ -n "$B" ] || { echo "usage: build_ggml_cpu.sh BUILD_DIR"; exit 1; }
SDK=/lib/gufo/sdk
E=$(cd "$(dirname "$0")/.." && pwd)
CMAKE=$(sed -n 's/.*"cmake" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
CC=$(sed -n 's/.*"c" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
NINJA=$(ls /nix/store/*-ninja-*/bin/ninja | head -1)
# The vendored tree is trimmed for add_subdirectory (no ggml.pc.in), so configure it as extension.cmake
# does: through a parent project.
mkdir -p "$B/wrapper"
cat > "$B/wrapper/CMakeLists.txt" <<CMAKE
cmake_minimum_required(VERSION 3.14)
project(ggml_cpu_check C CXX)
add_subdirectory($E/third_party/ggml ggml)
CMAKE
if [ ! -f "$B/build.ninja" ]; then
  "$CMAKE" -S "$B/wrapper" -B "$B" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_C_COMPILER="$CC" \
    -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_HIP=OFF -DGGML_CPU=ON \
    -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF $GGML_CMAKE_ARGS > "$B.configure.log" 2>&1 \
    || { tail -20 "$B.configure.log"; exit 1; }
fi
"$CMAKE" --build "$B" -j ${JOBS:-8} --target ggml-base ggml-cpu > "$B.build.log" 2>&1 || { grep -E "error" "$B.build.log" | head; exit 1; }
dirname "$(find "$B" -name libggml-cpu.a | head -1)"
