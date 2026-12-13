#!/bin/sh
# Vision encoder on the GPU (HIP) inside gufo-runtime with /dev/kfd and /dev/dri: llama.cpp's mtmd on the GPU
# (as llama-server --mmproj) against the extension's encoder on ggml's HIP backend, both linked against the same
# HIP llama.cpp build, with and without flash attention, on the images of make_vision_images.py. Prints the
# comparison for each image (exact first; on a mismatch, the closeness numbers).
# Usage: run_vision_gpu_check.sh MODEL_FIRST_SHARD MMPROJ LLAMA_SRC LLAMA_HIP_BUILD IMAGE_DIR
# GPU use: one process at a time, ~1.4 GiB of weights (extension) or ~2.6 GiB (mtmd, with the audio tower)
# plus up to ~0.8 GiB of compute.
set -e
MODEL=$1; MMPROJ=$2; L=$3; LB=$4; IMG=$5
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
W=$(mktemp -d)
$CXX -std=c++17 -O2 -o $W/image_embd $T/reference/image_embd.cpp -I$L/include -I$L/tools/mtmd -I$L/ggml/include \
  -L$LB/bin -lmtmd -lllama -lggml -lggml-base
$CXX -std=c++20 -O2 -DVISION_CHECK_GPU -include $SDK/support/libstdcxx_noinline.hpp -o $W/check $T/vision_check.cpp $E/src/vision.cpp \
  $E/src/vision_encoder.cpp -I$E/src -I$SDK/include -I$SDK/public-include -I$L/ggml/include \
  -L$LB/bin -lggml -lggml-hip -lggml-cpu -lggml-base -lpthread
export LD_LIBRARY_PATH=$LB/bin
fail=0
for fa in nofa fa; do
  images="native resized halfeven tiny tall"; [ $fa = fa ] && images="$images capped"
  args=""
  for img in $images; do
    GPU=1 $W/image_embd "$MODEL" "$MMPROJ" $IMG/$img.ppm $W/$img.$fa.f32 $fa > $W/log 2>&1 || { tail -5 $W/log; exit 1; }
    echo "reference $img ($fa): $(tail -1 $W/log)"
    args="$args $IMG/$img.ppm 2116 $W/$img.$fa.f32"
  done
  [ $fa = fa ] && flag=fa || flag=
  echo "== flash attention: $fa, exact"
  BACKEND=gpu $W/check "$MMPROJ" exact $flag $args || { fail=1; echo "== flash attention: $fa, closeness";
    BACKEND=gpu $W/check "$MMPROJ" close $flag $args || true; }
done
rm -rf $W
[ $fail = 0 ] && echo "PASS: HIP encoder matches llama.cpp's HIP mtmd exactly" || { echo "NOT EXACT (see closeness above)"; exit 1; }
