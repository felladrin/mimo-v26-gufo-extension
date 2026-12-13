#!/bin/sh
# Inside gufo-runtime: render the template cases with llama.cpp's own chat path
# (reference/render_template_llama.cpp) and compare each with the Jinja reference (template_ref.txt).
# Usage: run_template_llama_check.sh LLAMA_SRC LLAMA_CPU_BUILD   (exit 1 when a case differs)
set -e
L=$1; LB=$2
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); D=$T/data
W=$(mktemp -d)
$CXX -std=c++17 -O1 -o $W/render $T/reference/render_template_llama.cpp \
  -I$L/common -I$L/include -I$L/ggml/include -I$L/vendor -L$LB/bin -lllama-common -lllama -lggml -lggml-base
LD_LIBRARY_PATH=$LB/bin $W/render $D/chat_template.jinja $D/template_cases.json > $W/llama.raw
# Known llama.cpp difference: its JSON wraps an integer above INT64_MAX (the fixture's x-big,
# 12345678901234567890, renders as -6101065172474983726); Python and this extension keep the digits.
known=$(grep -c -- '-6101065172474983726' $W/llama.raw || true)
sed 's/"x-big": -6101065172474983726/"x-big": 12345678901234567890/' $W/llama.raw > $W/llama.txt
echo "llama.cpp int64 wrap of x-big seen in $known rendered lines (known difference, normalized)"
fail=0; n=0
for name in $(sed -n 's/^### \(.*\)/\1/p' $W/llama.txt | grep -v '^END$'); do
  n=$((n + 1))
  a=$(awk -v n="### $name" '$0==n{on=1;next} on&&/^### END$/{exit} on' $W/llama.txt)
  b=$(awk -v n="### $name" '$0==n{on=1;next} on&&/^### END$/{exit} on' $D/template_ref.txt)
  if [ "$a" != "$b" ]; then
    fail=1; echo "DIFF $name"
    # first differing line (the runtime image has no diff)
    printf '%s\n' "$b" > $W/jinja; printf '%s\n' "$a" > $W/llamacpp
    awk 'NR==FNR{j[FNR]=$0; nj=FNR; next} { if (j[FNR] != $0) { a=j[FNR]; i=1; while (substr(a,i,1) == substr($0,i,1)) i++; s=(i>60?i-60:1)
           print "  jinja:     ..." substr(a,s,160); print "  llama.cpp: ..." substr($0,s,160); found=1; exit } }
         END { if (!found) print "  (one is a prefix of the other)" }' $W/jinja $W/llamacpp
  fi
done
rm -rf $W
[ $fail = 0 ] && echo "PASS: $n cases render the same in llama.cpp" || { echo "FAIL: $n cases compared"; exit 1; }
