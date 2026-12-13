#!/bin/sh
# Inside gufo-runtime: build and run tool_call_check against the host's Qwen scanner from Gufo's source.
# Usage: run_tool_call_check.sh GUFO_SRC [GUFO_REF]   (GUFO_SRC: a Gufo git checkout; default ref v0.41.0)
set -e
G=$1; REF=${2:-v0.41.0}
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
W=$(mktemp -d)
$T/extract_qwen_scanner.sh "$G" $W/qwen_scanner.inc "$REF"
$CXX -std=c++20 -O2 -include $SDK/support/libstdcxx_noinline.hpp -o $W/check $T/tool_call_check.cpp \
  $E/src/chat_template.cpp -I$E/src -I$T -I$W -I$SDK/include -I$SDK/public-include
$W/check
rm -rf $W
