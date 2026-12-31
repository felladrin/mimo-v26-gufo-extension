#!/bin/sh
# Inside gufo-runtime WITH the GPU (/dev/kfd and /dev/dri), GUFO_EXTENSIONS_DIR set to a store with this extension: a
# prompt longer than 2048 tokens in one prefill pass (--prefill-ubatch 4096) must give the same first-token distribution
# as in passes of 2048. Above 2048 tokens a pass attends in several query chunks in the full-attention layers; until
# 1.0.0 the chunk loop stopped after the first chunk, and the load failed on a ggml_can_repeat assert.
# Usage: run_prefill_check.sh MODEL_FIRST_SHARD [gufo serve llm options...]   (options without spaces inside one)
# GPU use: two loads in turn, each the model's (about 90 GiB with every expert resident) plus an 8192-token context.
set -u
MODEL=$1; shift
EXTRA="$*"
T=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d)
LIMIT=${LIMIT:-0.01}
PORT=${PORT:-18093}
jq -n --rawfile t "$T/../third_party/llama.cpp/unicode.cpp" '{max_tokens: 1, temperature: 0, cache_prompt: false,
  logprobs: true, top_logprobs: 20,
  messages: [{role: "user", content: ("Here is some C++ source code:\n\n" + $t[:11000] + "\n\nIn one sentence, what does this code do?")}]}' \
  > $W/body.json
# run NAME [options]: serve, send the prompt, keep the first token's top-20 log-probabilities as {token: logprob}
run() {
  name=$1; shift
  gufo serve --host 127.0.0.1 --port $PORT --sessions 1 llm --model "$MODEL" --context 8192 --think off $EXTRA "$@" \
    > $W/$name.log 2>&1 &
  pid=$!
  for _ in $(seq 1800); do
    curl -sf http://127.0.0.1:$PORT/ready > /dev/null 2>&1 && break
    kill -0 $pid 2> /dev/null || break
    sleep 1
  done
  id=$(curl -sf http://127.0.0.1:$PORT/v1/models | jq -r '.data[0].id')
  jq --arg id "$id" '.model = $id' $W/body.json |
    curl -sf http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d @- > $W/$name.json
  rc=$?
  kill $pid 2> /dev/null
  wait $pid 2> /dev/null
  if [ $rc != 0 ]; then echo "FAIL: no answer ($name)"; tail -5 $W/$name.log; exit 1; fi
  jq '.choices[0].logprobs.content[0].top_logprobs | map({(.token): .logprob}) | add' $W/$name.json > $W/$name.top
  jq -e 'type == "object" and length > 0' $W/$name.top > /dev/null || { echo "FAIL: no top log-probabilities ($name)"; exit 1; }
}
run one --prefill-ubatch 4096
run split --prefill-ubatch 2048
n=$(jq '.usage.prompt_tokens' $W/one.json)
case $n in ''|*[!0-9]*) echo "FAIL: no prompt token count ($n)"; exit 1;; esac
if [ "$n" -le 2048 ] || [ "$n" -gt 4096 ]; then echo "FAIL: the prompt has $n tokens, not 2049-4096"; exit 1; fi
# KL(one || split) over the union of the two top-20 lists, each renormalized over it; a token missing from one list
# gets that list's lowest log-probability minus 1.
kl=$(jq -n --slurpfile p $W/one.top --slurpfile q $W/split.top '$p[0] as $p | $q[0] as $q |
  ($p | [.[]] | min - 1) as $fp | ($q | [.[]] | min - 1) as $fq | ($p + $q | keys) as $k |
  [$k[] | $p[.] // $fp] as $a | [$k[] | $q[.] // $fq] as $b |
  ([$a[] | exp] | add | log) as $za | ([$b[] | exp] | add | log) as $zb |
  [range($k | length) | ($a[.] - $za) as $x | ($b[.] - $zb) as $y | ($x | exp) * ($x - $y)] | add')
if ! awk -v k="$kl" 'BEGIN { exit !(k ~ /^-?[0-9.]+(e-?[0-9]+)?$/) }'; then echo "FAIL: no KL ($kl)"; exit 1; fi
echo "prompt: $n tokens; first token $(jq -c '.choices[0].logprobs.content[0].token' $W/one.json) in one pass, $(jq -c '.choices[0].logprobs.content[0].token' $W/split.json) in passes of 2048; KL $kl"
if awk -v k="$kl" -v l="$LIMIT" 'BEGIN { exit !(k > l) }'; then
  echo "FAIL: first-token KL $kl over $LIMIT between one prefill pass and passes of 2048"
  exit 1
fi
echo "PASS: first-token KL $kl is at most $LIMIT"
rm -rf $W
