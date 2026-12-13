#!/bin/sh
# Inside gufo-runtime: build options_check.cpp against the SDK headers and run it (no model, no GPU).
# Usage: run_options_check.sh
set -e
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
W=$(mktemp -d)
$CXX -std=c++20 -O1 -o $W/check $T/options_check.cpp -I$E/src -I$SDK/include -I$SDK/public-include
$W/check
rm -rf $W
