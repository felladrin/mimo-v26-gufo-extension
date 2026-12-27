#pragma once

#include "ggml.h"

namespace gufo::models::mimo_v26::engine {

// The causal mask of one full-attention flash-attention call: n queries at positions q0 .. q0 + n - 1
// over nkv key rows, F16 [nkv, n], 0 where key j is visible to query i (j <= q0 + i) and -inf elsewhere.
// Built in F16 only: an F32 [nkv, n] intermediate holds 4 B x nkv x n of the compute buffer (1 GiB at
// 131072 keys and 2048 queries). e = q0 - j + i + 1 is positive iff key j is visible. Rounding to F16
// keeps its sign (far keys round, or become +inf), and where the sign changes, |q0 - j| <= n <= 2048 is
// exact in F16.
inline ggml_tensor* causal_mask(ggml_context* c, int q0, int n, int nkv) {
  GGML_ASSERT(n >= 1 && n <= 2048);
  ggml_tensor* kj = ggml_scale_bias(c, ggml_arange(c, 0.0f, (float)nkv, 1.0f), -1.0f, (float)q0);  // q0 - j
  ggml_tensor* e = ggml_repeat_4d(c, ggml_reshape_2d(c, ggml_cast(c, kj, GGML_TYPE_F16), nkv, 1), nkv, n, 1, 1);
  e = ggml_add_inplace(c, e, ggml_reshape_2d(c, ggml_arange(c, 1.0f, (float)(n + 1), 1.0f), 1, n));
  return ggml_log_inplace(c, ggml_step_inplace(c, e));  // log(1) = 0, log(0) = -inf
}

}  // namespace gufo::models::mimo_v26::engine
