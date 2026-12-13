#!/bin/sh
# Regenerate the chat-template references in tests/data. Two steps, because the Jinja reference runs on the
# host and llama-tokenize inside gufo-runtime:
#   host:      uv run --no-project --with jinja2==3.1.6 python tests/reference/render_template.py \
#                tests/data/chat_template.jinja tests/data/template_cases.json > tests/data/template_ref.txt
#   container: make_template_refs.sh MODEL_FIRST_SHARD LLAMA_CPU_BUILD   (tokens, special parsing on)
# Never regenerate these together with a change to the code they check.
set -e
MODEL=$1; LB=$2
T=$(cd "$(dirname "$0")" && pwd); D=$T/data
W=$(mktemp -d)
export LD_LIBRARY_PATH=$LB/bin
awk -v w=$W '/^### END$/{close(f); next} /^### /{n++; f=sprintf("%s/t%03d.txt", w, n); first=1; next} {if(!first) printf "\n" > f; printf "%s", $0 > f; first=0}' $D/template_ref.txt
: > $D/template_ref_tokens.txt
for f in $W/t*.txt; do
  $LB/bin/llama-tokenize -m "$MODEL" -f $f --ids --log-disable --no-escape 2>/dev/null | tail -1 | tr -d '[],' >> $D/template_ref_tokens.txt
done
rm -rf $W
echo "template token references: $(wc -l < $D/template_ref_tokens.txt) conversations"
