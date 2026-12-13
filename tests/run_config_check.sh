#!/bin/sh
# Inside gufo-runtime, CPU only: build config_check.cpp and compare the configuration read from the GGUF
# (metadata and tensor shapes of every shard, no weights) with tests/data/hf-config-expected.txt.
# Usage: run_config_check.sh MODEL_FIRST_SHARD LLAMA_SRC LLAMA_CPU_BUILD [MTP_GGUF]  (libggml-base for gguf reading)
#   MTP_GGUF: a NextN sidecar (llama.cpp's mtp-*.gguf) to check against the model file's NextN layer
set -e
MODEL=$1; L=$2; LB=$3; MTP=${4:-}
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
W=$(mktemp -d)
# UBSan: a signed overflow in the configuration arithmetic must fail the check, not pass by chance
$CXX -std=c++20 -O2 -fsanitize=undefined -fno-sanitize-recover=all -o $W/check $T/config_check.cpp $E/src/config.cpp \
  -I$E/src -I$L/ggml/include -L$LB/bin -lggml-base -Wl,-rpath,$LB/bin
# shards of a split GGUF (NAME-00001-of-0000N.gguf) sit next to the first one
case "$MODEL" in
  *-00001-of-*.gguf) SHARDS=$(ls "${MODEL%-00001-of-*.gguf}"-0*-of-*.gguf) ;;
  *) SHARDS=$MODEL ;;
esac
$W/check $T/data/hf-config-expected.txt ${MTP:+--sidecar "$MTP"} $SHARDS
rm -rf $W
