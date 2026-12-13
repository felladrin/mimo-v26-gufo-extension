#!/bin/sh
# Vision encoder check inside gufo-runtime, CPU only (no GPU): builds llama.cpp's reference
# (tests/reference/image_embd.cpp, against a CPU-only llama.cpp build with the mtmd library) and the
# extension's check (tests/vision_check.cpp), encodes the synthetic images of make_vision_images.py with
# both, with and without flash attention, and compares the rows: exactly with the check linked against the
# reference's own ggml (graph and preprocessing) and, when GGML_VENDORED_LIB is given, on the vendored ggml.
# The vendored build must use llama.cpp's CPU options (GGML_CMAKE_ARGS=-DGGML_LLAMAFILE=ON for
# build_ggml_cpu.sh), then it is exact too. Without llamafile's sgemm, ggml's own BF16 kernels drift
# (measured 2026-12-13: min row cosine 0.535 and relative L2 5.3e-2 on the 2068-token image with flash
# attention, 0.93-0.9998 on the small ones): kernel rounding, not the graph.
# Usage: run_vision_check.sh MODEL_FIRST_SHARD MMPROJ LLAMA_SRC LLAMA_CPU_BUILD IMAGE_DIR [GGML_VENDORED_LIB]
#   IMAGE_DIR: written by make_vision_images.py (the runtime image has no Python).
#   GGML_VENDORED_LIB: directory with the vendored ggml's libggml-base.a and libggml-cpu.a (build_ggml_cpu.sh
#   with GGML_CMAKE_ARGS=-DGGML_LLAMAFILE=ON).
#   THREADS (environment): CPU threads, default 8.
set -e
MODEL=$1; MMPROJ=$2; L=$3; LB=$4; IMG=$5; GV=${6:-}
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
W=$(mktemp -d)
$CXX -std=c++17 -O2 -o $W/image_embd $T/reference/image_embd.cpp -I$L/include -I$L/tools/mtmd -I$L/ggml/include \
  -L$LB/bin -lmtmd -lllama -lggml -lggml-base
FLAGS="-std=c++20 -O2 -include $SDK/support/libstdcxx_noinline.hpp -I$E/src -I$SDK/include -I$SDK/public-include"
SRC="$T/vision_check.cpp $E/src/vision.cpp $E/src/vision_encoder.cpp"
$CXX $FLAGS -o $W/check_exact $SRC -I$L/ggml/include -L$LB/bin -lggml-cpu -lggml-base -lpthread
if [ -n "$GV" ]; then
  $CXX $FLAGS -o $W/check_vendored $SRC -I$E/third_party/ggml/include $GV/libggml-cpu.a $GV/libggml-base.a -fopenmp -lpthread
fi
export LD_LIBRARY_PATH=$LB/bin
fail=0
for fa in nofa fa; do
  args=""
  # capped (8272 patches) only with flash attention: without it the full layers hold 32 x 8272^2 F32 scores
  # (8.2 GiB) per softmax.
  images="native resized halfeven tiny tall"; [ $fa = fa ] && images="$images capped"
  for img in $images; do
    # mtmd ignores image_max_tokens for mimovl (it never lowers image_max_pixels), so both sides use the
    # default cap, 2116 tokens.
    $W/image_embd "$MODEL" "$MMPROJ" $IMG/$img.ppm $W/$img.$fa.f32 $fa > $W/log 2>&1 || { tail -5 $W/log; exit 1; }
    echo "reference $img: $(tail -1 $W/log)"
    args="$args $IMG/$img.ppm 2116 $W/$img.$fa.f32"
  done
  [ $fa = fa ] && flag=fa || flag=
  echo "== flash attention: $fa, reference's ggml"
  $W/check_exact "$MMPROJ" exact $flag $args || fail=1
  if [ -n "$GV" ]; then
    echo "== flash attention: $fa, vendored ggml"
    $W/check_vendored "$MMPROJ" exact $flag $args || fail=1
  fi
done
rm -rf $W
[ $fail = 0 ] && echo "PASS: vision encoder matches llama.cpp" || { echo "FAIL"; exit 1; }
