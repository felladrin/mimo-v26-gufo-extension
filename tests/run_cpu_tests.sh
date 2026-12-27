#!/bin/sh
# Inside gufo-runtime, CPU only: every check that needs no GPU (configuration, provider options, tokenizer, chat template, tool
# calls, image grid, vision encoder, causal mask). Usage: run_cpu_tests.sh MODEL_FIRST_SHARD MMPROJ LLAMA_SRC LLAMA_CPU_BUILD GUFO_SRC IMAGE_DIR
#   [GGML_VENDORED_LIB]   (see run_vision_check.sh)
# MTP_GGUF (environment): a NextN sidecar for the configuration check (run_config_check.sh)
set -e
MODEL=$1; MMPROJ=$2; L=$3; LB=$4; G=$5; IMG=$6; GV=${7:-}
T=$(cd "$(dirname "$0")" && pwd)
echo "## configuration"; $T/run_config_check.sh "$MODEL" "$L" "$LB" "${MTP_GGUF:-}"
echo "## provider options"; $T/run_options_check.sh
echo "## tokenizer"; $T/run_tokenizer_check.sh "$MODEL" "$L" "$LB"
echo "## chat template"; $T/run_template_check.sh "$MODEL" "$L" "$LB"
echo "## chat template, llama.cpp path"; $T/run_template_llama_check.sh "$L" "$LB"
echo "## tool calls"; $T/run_tool_call_check.sh "$G"
echo "## image grid"; $T/run_vision_plan_check.sh
echo "## vision encoder"; $T/run_vision_check.sh "$MODEL" "$MMPROJ" "$L" "$LB" "$IMG" $GV
echo "## causal mask"; $T/run_causal_mask_check.sh $GV
echo "ALL CPU CHECKS PASSED"
