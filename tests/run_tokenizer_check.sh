#!/bin/sh
# Inside gufo-runtime: build the standalone tokenizer check and compare it with the llama-tokenize references.
# Usage: run_tokenizer_check.sh MODEL_FIRST_SHARD LLAMA_SRC LLAMA_CPU_BUILD  (libggml-base for gguf reading)
set -e
MODEL=$1; L=$2; LB=$3
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T"); D=$T/data
W=$(mktemp -d)
$CXX -std=c++20 -O2 -o $W/check $T/tokenizer_corpus_check.cpp $E/src/tokenizer.cpp \
  $E/third_party/llama.cpp/unicode.cpp $E/third_party/llama.cpp/unicode-data.cpp \
  -I$E/src -I$T -I$E/third_party/llama.cpp -I$L/ggml/include -L$LB/bin -lggml-base -Wl,-rpath,$LB/bin
$W/check "$MODEL" plain $D/tokenizer_corpus.txt $D/tokenizer_ref.txt
$W/check "$MODEL" special $D/tokenizer_corpus_special.txt $D/tokenizer_ref_special.txt
fail=0
for f in $D/tokenizer_files/*.txt; do
  $W/check "$MODEL" plain --file $f > $W/ours.ids
  ours=$(tr -s ' \n' '\n\n' < $W/ours.ids | grep -c .); ref=$(tr -s ' \n' '\n\n' < ${f%.txt}.ids | grep -c .)
  if [ "$(tr -s ' \n' ' ' < $W/ours.ids | sed 's/ $//')" = "$(tr -s ' \n' ' ' < ${f%.txt}.ids | sed 's/ $//')" ]; then
    echo "PASS $(basename $f): $ours tokens"
  else
    echo "FAIL $(basename $f): ours $ours tokens, ref $ref"; fail=1
  fi
done
rm -rf $W
exit $fail
