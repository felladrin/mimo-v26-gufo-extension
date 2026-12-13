#!/bin/sh
# Inside gufo-runtime: build and run vision_plan_check against the SDK headers (CPU, no model files).
set -e
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
W=$(mktemp -d)
$CXX -std=c++20 -O2 -include $SDK/support/libstdcxx_noinline.hpp -o $W/check $T/vision_plan_check.cpp $E/src/vision.cpp \
  -I$E/src -I$SDK/include -I$SDK/public-include
$W/check
rm -rf $W
