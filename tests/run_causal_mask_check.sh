#!/bin/sh
# Inside gufo-runtime: build the vendored ggml's CPU backend and causal_mask_check against it, and run it
# (no model, no GPU).
# Usage: run_causal_mask_check.sh [GGML_VENDORED_LIB]   (a build_ggml_cpu.sh output to reuse, see run_vision_check.sh)
set -e
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
W=$(mktemp -d)
GV=${1:-$(JOBS=$(nproc) $T/build_ggml_cpu.sh $W/ggml)}
$CXX -std=c++20 -O2 -o $W/check $T/causal_mask_check.cpp -I$E/src -I$E/third_party/ggml/include \
  $GV/libggml-cpu.a $GV/libggml-base.a -fopenmp -lpthread
$W/check
rm -rf $W
