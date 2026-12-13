#!/bin/sh
# Inside gufo-runtime: build the chat-template check against the SDK headers and run it.
# Usage: run_template_check.sh MODEL_FIRST_SHARD LLAMA_SRC LLAMA_CPU_BUILD  (libggml-base for gguf reading)
set -e
MODEL=$1; L=$2; LB=$3
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T"); D=$T/data
W=$(mktemp -d)
$CXX -std=c++20 -O2 -include $SDK/support/libstdcxx_noinline.hpp -o $W/check $T/template_check.cpp \
  $E/src/chat_template.cpp $E/src/tokenizer.cpp $E/third_party/llama.cpp/unicode.cpp $E/third_party/llama.cpp/unicode-data.cpp \
  -I$E/src -I$T -I$E/third_party/llama.cpp -I$L/ggml/include -I$SDK/include -I$SDK/public-include \
  -L$LB/bin -lggml-base -Wl,-rpath,$LB/bin
$W/check "$MODEL" $D/template_cases.json $D/template_ref.txt $D/template_ref_tokens.txt
rm -rf $W
