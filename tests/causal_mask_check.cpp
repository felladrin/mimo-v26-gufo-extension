// The full-attention causal mask (src/causal_mask.hpp) on the vendored ggml's CPU backend, against the
// rule (key j visible to query i iff j <= q0 + i: exactly 0 or -inf in F16) and against the F32
// construction it replaced, over prefill steps split into flash-attention calls of 2048 queries as
// engine.cpp does, the last call partial. The old mask compares by value: on the CPU its zeros are -0
// (ggml's CPU scale adds no bias), which flash attention adds as 0. It also fails when the mask's compute
// buffer reaches 4 B per element, what an F32 [nkv, n] tensor alone takes (the F32 construction needed 6).
// Usage: causal_mask_check   (built by run_causal_mask_check.sh)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "causal_mask.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

namespace e = gufo::models::mimo_v26::engine;

static ggml_tensor* old_mask(ggml_context* c, int q0, int n, int nkv) {
  ggml_tensor* kpos = ggml_arange(c, 0.0f, (float)nkv, 1.0f);
  ggml_tensor* qpos = ggml_arange(c, (float)q0, (float)(q0 + n), 1.0f);
  ggml_tensor* diff = ggml_sub(c, ggml_repeat_4d(c, ggml_reshape_2d(c, kpos, nkv, 1), nkv, n, 1, 1), ggml_reshape_2d(c, qpos, 1, n));
  return ggml_cast(c, ggml_scale(c, ggml_step(c, diff), -1e30f), GGML_TYPE_F16);
}

static std::vector<ggml_fp16_t> compute(ggml_backend_t be, bool old, int q0, int n, int nkv, size_t* buffer) {
  ggml_context* c = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});
  ggml_tensor* m = old ? old_mask(c, q0, n, nkv) : e::causal_mask(c, q0, n, nkv);
  ggml_set_output(m);
  ggml_cgraph* gf = ggml_new_graph(c);
  ggml_build_forward_expand(gf, m);
  ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
  if (!ggml_gallocr_alloc_graph(ga, gf) || ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
    std::printf("FAIL: graph did not run\n");
    std::exit(1);
  }
  *buffer = ggml_gallocr_get_buffer_size(ga, 0);
  std::vector<ggml_fp16_t> v(ggml_nelements(m));
  ggml_backend_tensor_get(m, v.data(), 0, ggml_nbytes(m));
  ggml_gallocr_free(ga);
  ggml_free(c);
  return v;
}

int main() {
  ggml_backend_t be = ggml_backend_cpu_init();
  ggml_backend_cpu_set_n_threads(be, (int)std::thread::hardware_concurrency());
  const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
  // (p0, T): first steps, MTP verification (T = 2), a short last step, steps past F16's largest finite
  // value (65504), steps with more than one flash-attention call, and the step that ends at 131072.
  const int steps[][2] = {{0, 2},     {0, 7},     {5, 300},   {0, 2048},  {2048, 2048}, {32768, 707}, {65535, 2},
                          {100, 5000}, {65000, 2048}, {70000, 4500}, {129024, 2048}};
  int failures = 0;
  for (const auto& st : steps) {
    const int p0 = st[0], T = st[1];
    for (int a = 0; a < T; a += 2048) {
      const int n = std::min(2048, T - a), q0 = p0 + a, nkv = (q0 + n + 255) / 256 * 256;
      size_t buf_new = 0, buf_old = 0;
      const std::vector<ggml_fp16_t> nw = compute(be, false, q0, n, nkv, &buf_new);
      const std::vector<ggml_fp16_t> od = compute(be, true, q0, n, nkv, &buf_old);
      long bad_rule = 0, bad_old = 0;
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < nkv; ++j) {
          const size_t k = (size_t)i * nkv + j;
          const ggml_fp16_t want = j <= q0 + i ? zero : ninf;
          if (std::memcmp(&nw[k], &want, sizeof want) != 0) ++bad_rule;
          if (ggml_fp16_to_fp32(nw[k]) != ggml_fp16_to_fp32(od[k])) ++bad_old;
        }
      const double per = (double)buf_new / ((double)nkv * n);
      const bool ok = bad_rule == 0 && bad_old == 0 && per < 4.0;
      if (!ok) ++failures;
      std::printf("%s q0 %d n %d nkv %d: %ld off the rule, %ld differ from the old mask, buffer %.2f B/element (old %.2f)\n",
                  ok ? "ok  " : "FAIL", q0, n, nkv, bad_rule, bad_old, per, (double)buf_old / ((double)nkv * n));
    }
  }
  ggml_backend_free(be);
  std::printf(failures ? "FAIL: %d mask(s)\n" : "PASS: every mask\n", failures);
  return failures ? 1 : 0;
}
