// Flash attention of the full-attention layers' shape (head sizes 192 and 128, 64 query heads on 4 KV heads, F16 keys
// and values, an F16 causal mask, 512 queries at the end of the keys, F32 precision asked as engine.cpp does) on the
// vendored ggml's HIP backend, against a reference computed in double on the host. On RDNA3 these prefill calls run
// the WMMA kernel (fattn.cu, MMA_F16). With F16 V accumulators it lost keys at long context: one accumulator runs over
// a block's whole key range, every softmax weight is at most 1/8 (FATTN_KQ_MAX_OFFSET), and once the sum is large a
// 16-key step adds less than half an F16 unit. Two inputs: queries of 0 (every visible key has the same weight, so the
// answer is the mean of the visible values, checked everywhere) and random queries (diffuse attention, checked on 16
// query and head pairs).
// Usage: fattn_gpu_check   (built by run_fattn_gpu_check.sh)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cuda.h"

namespace {

constexpr int Dk = 192, Dv = 128, H = 64, Hk = 4, NQ = 512;
constexpr double kTolerance = 5e-3;  // largest absolute error allowed; the values are about 0.5 or 1

struct Rng {
  uint64_t s;
  float next() {  // [-1, 1)
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((s >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;
  }
};

// The output, [NQ][H][Dv]: query i sits at position nkv - NQ + i and sees keys 0 .. nkv - NQ + i.
std::vector<float> attend(ggml_backend_t be, int nkv, const std::vector<float>& q, const std::vector<ggml_fp16_t>& k,
                          const std::vector<ggml_fp16_t>& v) {
  ggml_context* c = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
  ggml_tensor* tq = ggml_new_tensor_3d(c, GGML_TYPE_F32, Dk, NQ, H);
  ggml_tensor* tk = ggml_new_tensor_3d(c, GGML_TYPE_F16, Dk, nkv, Hk);
  ggml_tensor* tv = ggml_new_tensor_3d(c, GGML_TYPE_F16, Dv, nkv, Hk);
  ggml_tensor* tm = ggml_new_tensor_2d(c, GGML_TYPE_F16, nkv, NQ);
  ggml_tensor* o = ggml_flash_attn_ext(c, tq, tk, tv, tm, 1.0f / std::sqrt((float)Dk), 0.0f, 0.0f);
  ggml_prec_set_acc(o, GGML_PREC_F32);
  ggml_cgraph* gf = ggml_new_graph(c);
  ggml_build_forward_expand(gf, o);
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
  std::vector<ggml_fp16_t> m((size_t)nkv * NQ, ggml_fp32_to_fp16(-INFINITY));
  for (int i = 0; i < NQ; ++i) std::fill_n(m.begin() + (size_t)i * nkv, nkv - NQ + i + 1, ggml_fp32_to_fp16(0.0f));
  ggml_backend_tensor_set(tq, q.data(), 0, ggml_nbytes(tq));
  ggml_backend_tensor_set(tk, k.data(), 0, ggml_nbytes(tk));
  ggml_backend_tensor_set(tv, v.data(), 0, ggml_nbytes(tv));
  ggml_backend_tensor_set(tm, m.data(), 0, ggml_nbytes(tm));
  if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
    std::printf("FAIL: graph did not run\n");
    std::exit(1);
  }
  std::vector<float> out((size_t)NQ * H * Dv);
  ggml_backend_tensor_get(o, out.data(), 0, ggml_nbytes(o));
  ggml_backend_buffer_free(buf);
  ggml_free(c);
  return out;
}

double f16(ggml_fp16_t x) { return ggml_fp16_to_fp32(x); }

// Queries of 0: the reference is the mean of the visible values of the query head's KV head.
double zero_queries(ggml_backend_t be, int nkv) {
  Rng r{1};
  std::vector<float> q((size_t)Dk * NQ * H, 0.0f);
  std::vector<ggml_fp16_t> k((size_t)Dk * nkv * Hk), v((size_t)Dv * nkv * Hk);
  for (auto& x : k) x = ggml_fp32_to_fp16(r.next());
  for (auto& x : v) x = ggml_fp32_to_fp16(1.0f + 0.5f * r.next());
  const std::vector<float> out = attend(be, nkv, q, k, v);
  double err = 0;
  for (int kh = 0; kh < Hk; ++kh) {
    std::vector<double> sum(Dv, 0.0);
    for (int j = 0; j < nkv; ++j) {
      for (int d = 0; d < Dv; ++d) sum[d] += f16(v[((size_t)kh * nkv + j) * Dv + d]);
      const int i = j - (nkv - NQ);  // the query that sees keys 0 .. j
      if (i < 0) continue;
      for (int h = kh * (H / Hk); h < (kh + 1) * (H / Hk); ++h)
        for (int d = 0; d < Dv; ++d) err = std::max(err, std::fabs(out[((size_t)i * H + h) * Dv + d] - sum[d] / (j + 1)));
    }
  }
  return err;
}

// Random queries and keys: attention spread over many keys, the reference in double on sampled pairs.
double random_queries(ggml_backend_t be, int nkv) {
  Rng r{2};
  std::vector<float> q((size_t)Dk * NQ * H);
  std::vector<ggml_fp16_t> k((size_t)Dk * nkv * Hk), v((size_t)Dv * nkv * Hk);
  for (auto& x : q) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(r.next()));  // the kernel reads Q as F16
  for (auto& x : k) x = ggml_fp32_to_fp16(r.next());
  for (auto& x : v) x = ggml_fp32_to_fp16(0.5f + 0.5f * r.next());
  const std::vector<float> out = attend(be, nkv, q, k, v);
  const double scale = 1.0 / std::sqrt((double)Dk);
  double err = 0;
  for (int i : {0, 1, NQ / 2, NQ - 1})
    for (int h : {0, 17, 42, H - 1}) {
      const int kh = h / (H / Hk), nvis = nkv - NQ + i + 1;
      std::vector<double> s(nvis);
      for (int j = 0; j < nvis; ++j) {
        double dot = 0;
        for (int d = 0; d < Dk; ++d) dot += q[((size_t)h * NQ + i) * Dk + d] * f16(k[((size_t)kh * nkv + j) * Dk + d]);
        s[j] = dot * scale;
      }
      const double mx = *std::max_element(s.begin(), s.end());
      double den = 0;
      std::vector<double> num(Dv, 0.0);
      for (int j = 0; j < nvis; ++j) {
        const double p = std::exp(s[j] - mx);
        den += p;
        for (int d = 0; d < Dv; ++d) num[d] += p * f16(v[((size_t)kh * nkv + j) * Dv + d]);
      }
      for (int d = 0; d < Dv; ++d) err = std::max(err, std::fabs(out[((size_t)i * H + h) * Dv + d] - num[d] / den));
    }
  return err;
}

}  // namespace

int main() {
  ggml_backend_t be = ggml_backend_cuda_init(0);
  if (!be) {
    std::printf("FAIL: no HIP device\n");
    return 1;
  }
  int failures = 0;
  for (int nkv : {4096, 32768, 131072}) {
    const double ez = zero_queries(be, nkv), er = random_queries(be, nkv);
    const bool ok = ez <= kTolerance && er <= kTolerance;
    failures += !ok;
    std::printf("%s: %6d keys, largest error %.2e (queries of 0), %.2e (random queries)\n", ok ? "ok" : "FAIL", nkv, ez, er);
  }
  ggml_backend_free(be);
  if (failures) {
    std::printf("FAIL: %d of 3 key counts over %.0e\n", failures, kTolerance);
    return 1;
  }
  std::printf("PASS: flash attention matches the reference within %.0e at 4,096 to 131,072 keys\n", kTolerance);
  return 0;
}
