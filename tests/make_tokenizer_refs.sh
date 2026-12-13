#!/bin/sh
# Inside gufo-runtime: regenerate the tokenizer references in tests/data with a CPU-only llama.cpp's
# llama-tokenize (vocab only). Usage: make_tokenizer_refs.sh MODEL_FIRST_SHARD LLAMA_CPU_BUILD
# Never regenerate these together with a change to the code they check.
set -e
MODEL=$1; LB=$2
T=$(cd "$(dirname "$0")" && pwd); D=$T/data
W=$(mktemp -d)
export LD_LIBRARY_PATH=$LB/bin
tok() { $LB/bin/llama-tokenize -m "$MODEL" -f "$1" --ids --log-disable --no-escape $2 2>/dev/null | tail -1 | tr -d '[],'; }
refs() {  # CORPUS OUT FLAGS
  : > $2
  grep -v '^## ' $1 | while IFS= read -r line; do
    printf '%b' "$line" > $W/case.txt
    echo "$(tok $W/case.txt "$3")" >> $2
  done
}
refs $D/tokenizer_corpus.txt $D/tokenizer_ref.txt --no-parse-special
refs $D/tokenizer_corpus_special.txt $D/tokenizer_ref_special.txt ""
for f in $D/tokenizer_files/*.txt; do
  tok $f --no-parse-special > ${f%.txt}.ids
done
rm -rf $W
echo "references: $(wc -l < $D/tokenizer_ref.txt) plain, $(wc -l < $D/tokenizer_ref_special.txt) special, $(ls $D/tokenizer_files/*.ids | wc -l) files"
