// The vendored ggml's prefill kernels for MiMo (third_party/ggml/src/ggml-cuda/mimo.cu) on the HIP backend against
// ggml's CPU backend, on smaller versions of the model's shapes:
// - the routed experts (MUL_MAT_ID, 32 experts, 8 used) in each expert type the kernel reads (IQ2_XXS, IQ3_XXS, IQ2_XS,
//   IQ1_M, Q2_K): gate + up + swiglu, which HIP fuses into one kernel, and the down projection alone; at 48 tokens (12
//   routed per expert, below the kernel's 16, so ggml's own kernels), 64 (16, 64-token tiles), 160 and 600 (40 and 150,
//   128-token tiles), and 64 tokens all routed to experts 0-7 (full 64-token tiles);
// - the dense Q6_K matmul over 256 tokens (ggml's) and 600 (hipBLASLt), and over 600 with the residual add that HIP
//   fuses into it;
// - the F32 router matmul at 16 tokens (ggml's), 33 and 600.
// Each output must be within an NMSE of 5e-4 of the CPU's (test-backend-ops' limit for MUL_MAT), and each case must run
// on the kernel it is meant for: ggml's fusion counters, which mimo.cu also feeds, say whether the port ran.
// Usage: prefill_kernels_gpu_check   (built by run_prefill_kernels_gpu_check.sh)
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

namespace {

constexpr double kMaxNmse = 5e-4;

struct Rng {
  uint64_t s;
  float next() {  // [-1, 1)
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((s >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;
  }
  int below(int n) { return (int)((next() + 1.0f) * 0.5f * n) % n; }
};

std::vector<uint8_t> quantize(ggml_type type, const std::vector<float>& f, int64_t n_per_row) {
  std::vector<uint8_t> q(ggml_row_size(type, (int64_t)f.size()));
  const std::vector<float> imatrix(n_per_row, 1.0f);  // as test-backend-ops: some types require one
  ggml_quantize_chunk(type, f.data(), q.data(), 0, (int64_t)f.size() / n_per_row, n_per_row, imatrix.data());
  return q;
}

// The bytes of one input: values in [-1, 1), quantized to the tensor's type; for I32 (expert ids [n_used, n_tokens]),
// n_used distinct experts per token out of the first n_experts.
std::vector<uint8_t> make_input(const ggml_tensor* t, Rng& r, int n_experts) {
  const int64_t n = ggml_nelements(t);
  if (t->type == GGML_TYPE_I32) {
    std::vector<int32_t> ids(n);
    for (int64_t tok = 0; tok < t->ne[1]; ++tok)
      for (int64_t k = 0; k < t->ne[0]; ++k) {
        int32_t e;
        bool seen;
        do {
          e = r.below(n_experts);
          seen = false;
          for (int64_t j = 0; j < k; ++j) seen |= ids[tok * t->ne[0] + j] == e;
        } while (seen);
        ids[tok * t->ne[0] + k] = e;
      }
    return {(const uint8_t*)ids.data(), (const uint8_t*)(ids.data() + n)};
  }
  std::vector<float> f(n);
  for (auto& x : f) x = r.next();
  if (t->type == GGML_TYPE_F32) return {(const uint8_t*)f.data(), (const uint8_t*)(f.data() + n)};
  return quantize(t->type, f, t->ne[0]);
}

// Builds the graph with build (which creates its inputs through in), runs it on be and returns the output. The input
// bytes are made on the first call (data empty) and reused on the next, so both backends get the same inputs.
using Build = std::function<ggml_tensor*(ggml_context*, const std::function<ggml_tensor*(ggml_tensor*)>&)>;

std::vector<float> run(ggml_backend_t be, const Build& build, std::vector<std::vector<uint8_t>>& data, int n_experts) {
  ggml_context* c = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
  std::vector<ggml_tensor*> inputs;
  ggml_tensor* out = build(c, [&](ggml_tensor* t) { inputs.push_back(t); return t; });
  ggml_cgraph* gf = ggml_new_graph(c);
  ggml_build_forward_expand(gf, out);
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
  Rng r{7};
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (data.size() == i) data.push_back(make_input(inputs[i], r, n_experts));
    ggml_backend_tensor_set(inputs[i], data[i].data(), 0, ggml_nbytes(inputs[i]));
  }
  if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
    std::printf("FAIL: graph did not run\n");
    std::exit(1);
  }
  std::vector<float> o(ggml_nelements(out));
  ggml_backend_tensor_get(out, o.data(), 0, ggml_nbytes(out));
  ggml_backend_buffer_free(buf);
  ggml_free(c);
  return o;
}

double nmse(const std::vector<float>& ref, const std::vector<float>& x) {
  double num = 0, den = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    num += (double)(ref[i] - x[i]) * (ref[i] - x[i]);
    den += (double)ref[i] * ref[i];
  }
  return num / den;
}

// ggml's fusion counters on the HIP device (the interface proto/run.cpp uses): the count of label since the last call.
uint64_t fused(const char* label) {
  ggml_backend_reg_t reg = ggml_backend_cuda_reg();
  auto get = (void* (*)(ggml_backend_dev_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
  auto init = (void (*)(void*))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
  auto stats = (int (*)(void*, const char**, uint64_t*, int))ggml_backend_reg_get_proc_address(
      reg, "ggml_backend_fusion_stats_get");
  auto reset = (void (*)(void*))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_reset");
  if (!get || !init || !stats || !reset) {
    std::printf("FAIL: no fusion counters in this ggml\n");
    std::exit(1);
  }
  static void* f = [&] { void* p = get(ggml_backend_reg_dev_get(reg, 0)); init(p); return p; }();
  if (!label) {
    reset(f);
    return 0;
  }
  const int n = stats(f, nullptr, nullptr, 0);
  std::vector<const char*> labels(n);
  std::vector<uint64_t> counts(n);
  stats(f, labels.data(), counts.data(), n);
  uint64_t c = 0;
  for (int i = 0; i < n; ++i) c += std::strcmp(labels[i], label) == 0 ? counts[i] : 0;
  reset(f);
  return c;
}

}  // namespace

int main() {
  ggml_backend_t gpu = ggml_backend_cuda_init(0);
  ggml_backend_t cpu = ggml_backend_cpu_init();
  if (!gpu || !cpu) {
    std::printf("FAIL: no %s backend\n", gpu ? "CPU" : "HIP");
    return 1;
  }
  ggml_backend_cpu_set_n_threads(cpu, 16);
  fused(nullptr);  // counting from here on (it turns HIP graph replay off)
  int checks = 0, failures = 0;
  // label: the counter of the kernel the case is meant for; port: whether that kernel must run (or must not)
  auto check = [&](const std::string& what, const Build& b, const char* label, bool port, int n_experts = 0) {
    std::vector<std::vector<uint8_t>> data;
    const std::vector<float> ref = run(cpu, b, data, n_experts);
    fused(nullptr);
    const std::vector<float> got = run(gpu, b, data, n_experts);
    const bool ran = fused(label) > 0;
    const double e = nmse(ref, got);
    const bool ok = e <= kMaxNmse && ran == port;
    ++checks;
    failures += !ok;
    std::printf("%s: %-48s NMSE %.2e, %s%s\n", ok ? "ok" : "FAIL", what.c_str(), e, ran ? "port" : "ggml",
                ran == port ? "" : (port ? " (the port did not run)" : " (the port ran)"));
  };
  constexpr int64_t E = 32, U = 8, F = 256, D = 512;  // experts, used, expert rows, input width
  // n_exp experts in the routing: 8 puts every token on experts 0-7, so each holds 64 tokens at 64 tokens while the
  // average stays 16 (full tiles of 64)
  auto moe_case = [&](ggml_type t, int64_t T, int n_exp, bool glu) {
    const std::string what = std::string(glu ? "gate+up+swiglu " : "down ") + ggml_type_name(t) + ", " +
                             std::to_string(T) + " tokens" + (n_exp < E ? " on 8 experts" : "");
    check(what, [&](ggml_context* c, const auto& in) {
      if (!glu) {
        ggml_tensor* w = in(ggml_new_tensor_3d(c, t, F, D, E));
        ggml_tensor* x = in(ggml_new_tensor_3d(c, GGML_TYPE_F32, F, U, T));
        return ggml_mul_mat_id(c, w, x, in(ggml_new_tensor_2d(c, GGML_TYPE_I32, U, T)));
      }
      ggml_tensor* wg = in(ggml_new_tensor_3d(c, t, D, F, E));
      ggml_tensor* wu = in(ggml_new_tensor_3d(c, t, D, F, E));
      ggml_tensor* x = in(ggml_new_tensor_3d(c, GGML_TYPE_F32, D, 1, T));
      ggml_tensor* ids = in(ggml_new_tensor_2d(c, GGML_TYPE_I32, U, T));
      ggml_tensor* up = ggml_mul_mat_id(c, wu, x, ids);  // up first, as engine.cpp builds it
      ggml_tensor* gate = ggml_mul_mat_id(c, wg, x, ids);
      return ggml_swiglu_split(c, gate, up);
    }, glu ? "MUL_MAT_ID+GLU_MIMO_MOE" : "MUL_MAT_ID_MIMO_MOE", T * U >= 16 * E, n_exp);
  };
  for (ggml_type t : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ1_M, GGML_TYPE_Q2_K}) {
    for (bool glu : {true, false}) {
      for (int64_t T : {48, 64, 160, 600}) moe_case(t, T, E, glu);
      moe_case(t, 64, 8, glu);
    }
  }
  // A K -> M matmul of a weight of type t over T tokens.
  auto matmul = [](ggml_context* c, const auto& in, ggml_type t, int64_t K, int64_t M, int64_t T) {
    ggml_tensor* w = in(ggml_new_tensor_2d(c, t, K, M));
    return ggml_mul_mat(c, w, in(ggml_new_tensor_2d(c, GGML_TYPE_F32, K, T)));
  };
  for (int64_t T : {256, 600}) {
    check("dense q6_K, " + std::to_string(T) + " tokens", [&](ggml_context* c, const auto& in) {
      return matmul(c, in, GGML_TYPE_Q6_K, 1024, 512, T);
    }, "MUL_MAT_MIMO_BLT", T >= 512);
  }
  check("dense q6_K + residual, 600 tokens", [&](ggml_context* c, const auto& in) {
    ggml_tensor* y = matmul(c, in, GGML_TYPE_Q6_K, 1024, 512, 600);
    return ggml_add(c, y, in(ggml_new_tensor_2d(c, GGML_TYPE_F32, 512, 600)));
  }, "MUL_MAT+ADD_MIMO_BLT", true);
  for (int64_t T : {16, 33, 600}) {
    check("router f32, " + std::to_string(T) + " tokens", [&](ggml_context* c, const auto& in) {
      return matmul(c, in, GGML_TYPE_F32, 1024, 256, T);
    }, "MUL_MAT_MIMO_SGEMM", T >= 32);
  }
  ggml_backend_free(gpu);
  ggml_backend_free(cpu);
  if (failures) {
    std::printf("FAIL: %d of %d checks over NMSE %.0e or on the wrong kernel\n", failures, checks, kMaxNmse);
    return 1;
  }
  std::printf("PASS: %d checks within NMSE %.0e of the CPU backend, each on the kernel it names\n", checks, kMaxNmse);
  return 0;
}
