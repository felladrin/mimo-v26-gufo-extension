// Standalone driver for the engine (no Gufo): prefill a token file, then greedy decode.
// Usage: mimo_run MODEL.gguf TOKENS_FILE [--ctx N] [--ubatch N] [--cache-gib X] [--steps N] [--threads N] [--admit N]
//          [--mtp N (drafted decode steps)] [--no-mtp 1] [--mtp-gguf FILE] [--profile N] [--pprofile N]
// Prints "token ID: id=logprob ..." (top 5) per decode step for compare.py, timings on stderr.
#include "../src/engine.hpp"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace E = gufo::models::mimo_v26::engine;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// MIMO_FUSION_STATS: count the HIP backend's fused node groups (ggml's fusion-stats interface; it turns graph replay
// off while it counts) and print them after the prefill and after the decode.
static void* fusion_info() {
  static void* fi = [] () -> void* {
    if (!getenv("MIMO_FUSION_STATS")) return nullptr;
    ggml_backend_reg_t reg = ggml_backend_cuda_reg();
    auto get = (void* (*)(ggml_backend_dev_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
    auto init = (void (*)(void*))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
    if (!get || !init) { fprintf(stderr, "no fusion stats in this ggml\n"); return nullptr; }
    void* f = get(ggml_backend_reg_dev_get(reg, 0));
    init(f);
    return f;
  }();
  return fi;
}
static void fusion_dump(const char* what) {
  void* f = fusion_info();
  if (!f) return;
  ggml_backend_reg_t reg = ggml_backend_cuda_reg();
  auto get = (int (*)(void*, const char**, uint64_t*, int))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_get");
  auto reset = (void (*)(void*))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_reset");
  const int n = get(f, nullptr, nullptr, 0);
  std::vector<const char*> labels(n);
  std::vector<uint64_t> counts(n);
  get(f, labels.data(), counts.data(), n);
  fprintf(stderr, "fusions after %s:", what);
  for (int i = 0; i < n; ++i) if (counts[i]) fprintf(stderr, " %s=%llu", labels[i], (unsigned long long)counts[i]);
  fprintf(stderr, "\n");
  reset(f);
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s MODEL TOKENS [opts]\n", argv[0]); return 2; }
  E::Options o;
  o.model_path = argv[1];
  int steps = 16, profile = 0, mtp_steps = 0, pprofile = 0;
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    if (k == "--ctx") o.context = atoi(argv[i + 1]);
    else if (k == "--ubatch") o.ubatch = atoi(argv[i + 1]);
    else if (k == "--cache-gib") o.expert_cache_gib = atof(argv[i + 1]);
    else if (k == "--steps") steps = atoi(argv[i + 1]);
    else if (k == "--threads") o.cpu_threads = atoi(argv[i + 1]);
    else if (k == "--admit") o.admit_per_layer = atoi(argv[i + 1]);
    else if (k == "--profile") profile = atoi(argv[i + 1]);
    else if (k == "--pprofile") pprofile = atoi(argv[i + 1]);
    else if (k == "--mtp") mtp_steps = atoi(argv[i + 1]);
    else if (k == "--no-mtp") o.mtp = atoi(argv[i + 1]) == 0;
    else if (k == "--mtp-gguf") o.mtp_path = argv[i + 1];
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  std::vector<int32_t> toks;
  std::ifstream f(argv[2]);
  for (int32_t t; f >> t;) toks.push_back(t);
  if (toks.empty()) { fprintf(stderr, "no tokens\n"); return 2; }
  try {
    E::Load(o);
    (void)fusion_info();
    E::Session* s = E::CreateSession();
    const int ub = E::GetInfo().ubatch;
    double t0 = now();
    std::vector<float> lg;
    auto prefill = [&](E::Session* ss) {
      std::vector<float> out;
      for (size_t a = 0; a < toks.size(); a += ub) {
        const int n = (int)std::min<size_t>(ub, toks.size() - a);
        out = E::Forward(ss, std::span<const int32_t>(toks.data() + a, n), (int)a);
        if (E::HasMtp()) {
          // the NextN layer's rows for the last positions of the chunk (its window), then keep the last hidden row
          const int m = std::min(n, 128);
          std::vector<int> cols;
          for (int i = 0; i < m; ++i) cols.push_back(n - m + i - 1);
          (void)E::MtpDraft(ss, (int)a + n - m, std::span<const int32_t>(toks.data() + a + n - m, m), cols);
          E::SaveHidden(ss, n - 1);
        }
      }
      return out;
    };
    lg = prefill(s);
    const double tp = now() - t0;
    fprintf(stderr, "prefill %zu tokens in %.2f s = %.2f tok/s\n", toks.size(), tp, toks.size() / tp);
    fusion_dump("the prefill");
    int p = (int)toks.size();
    double td = 0;
    std::vector<int32_t> plain;
    for (int st = 0; st < steps; ++st) {
      float mx = *std::max_element(lg.begin(), lg.end());
      double z = 0;
      for (float v : lg) z += std::exp((double)v - mx);
      const double lz = mx + std::log(z);
      std::vector<int> idx(lg.size());
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
      printf("token %d:", idx[0]);
      for (int k = 0; k < 5; ++k) printf(" %d=%.4f", idx[k], lg[idx[k]] - lz);
      printf("\n");
      fflush(stdout);
      plain.push_back(idx[0]);
      if (st + 1 == steps) break;
      const int32_t next = idx[0];
      const double t1 = now();
      lg = E::Forward(s, std::span<const int32_t>(&next, 1), p++);
      td += now() - t1;
    }
    if (steps > 1) fprintf(stderr, "decode %d tokens in %.2f s = %.2f tok/s\n", steps - 1, td, (steps - 1) / td);
    fusion_dump("the decode");
    // --mtp N: a second session decodes N greedy tokens with one-token MTP drafts; they must equal the plain ones
    if (mtp_steps > 0 && E::HasMtp()) {
      E::Session* s2 = E::CreateSession();
      std::vector<float> l2 = prefill(s2);
      auto argmax = [&](const float* v) { return (int32_t)(std::max_element(v, v + E::GetInfo().vocab) - v); };
      int P = (int)toks.size(), drafts = 0, accepted = 0;
      std::vector<int32_t> out{argmax(l2.data())};
      int32_t pending = out[0];
      int32_t d = E::MtpDraft(s2, P, std::span<const int32_t>(&pending, 1), std::vector<int>{-1});
      const double t2 = now();
      while ((int)out.size() < mtp_steps) {
        const int32_t pair[2] = {pending, d};
        std::vector<float> v = E::Forward(s2, std::span<const int32_t>(pair, 2), P, {}, 2);
        const int32_t t = argmax(v.data());
        ++drafts;
        if (t == d) {
          ++accepted;
          const int32_t b = argmax(v.data() + E::GetInfo().vocab);
          out.push_back(d);
          out.push_back(b);
          P += 2;
          pending = b;
          const int32_t rows2[2] = {d, b};
          d = E::MtpDraft(s2, P - 1, std::span<const int32_t>(rows2, 2), std::vector<int>{0, 1});
        } else {
          out.push_back(t);
          P += 1;
          pending = t;
          d = E::MtpDraft(s2, P, std::span<const int32_t>(&t, 1), std::vector<int>{0});
        }
      }
      const double tm = now() - t2;
      size_t same = 0;
      while (same < std::min(out.size(), plain.size()) && out[same] == plain[same]) ++same;
      fprintf(stderr, "mtp: %zu tokens in %.2f s = %.2f tok/s (after the first), %d drafts, %d accepted (%.1f %%), "
              "matches plain greedy on %zu of %zu\n", out.size() - 1, tm, (out.size() - 1) / tm, drafts, accepted,
              100.0 * accepted / std::max(1, drafts), same, std::min(out.size(), plain.size()));
      E::DestroySession(s2);
    }
    // --pprofile N: N prefill passes of the first ubatch tokens (at position 0) per MIMO_PROF_SKIP_PREFILL variant
    // (1: experts off, 2: MoE off, 4: attention off, 16: head off; outputs wrong by design), after one warmup pass
    for (const int v : {0, 1, 2, 4, 16, 0}) {
      if (!pprofile) break;
      setenv("MIMO_PROF_SKIP_PREFILL", std::to_string(v).c_str(), 1);
      const int n = std::min<int>(ub, (int)toks.size());
      const std::span<const int32_t> first(toks.data(), n);
      (void)E::Forward(s, first, 0);
      const double t1 = now();
      for (int k = 0; k < pprofile; ++k) (void)E::Forward(s, first, 0);
      const double ms = (now() - t1) * 1000.0 / pprofile;
      fprintf(stderr, "pprofile skip=%d: %.1f ms per %d-token pass = %.1f tok/s\n", v, ms, n, n * 1000.0 / ms);
    }
    unsetenv("MIMO_PROF_SKIP_PREFILL");
    // --profile N: decode N tokens per MIMO_PROF_SKIP variant (outputs wrong by design), after 5 warmup tokens
    for (const int v : {0, 1, 2, 4, 8, 32, 16, 0}) {
      if (!profile) break;
      setenv("MIMO_PROF_SKIP", std::to_string(v).c_str(), 1);
      const int32_t tok = 785;
      for (int w = 0; w < 5; ++w) (void)E::Forward(s, std::span<const int32_t>(&tok, 1), p++);
      const double t1 = now();
      for (int k = 0; k < profile; ++k) (void)E::Forward(s, std::span<const int32_t>(&tok, 1), p++);
      fprintf(stderr, "profile skip=%d: %.2f ms/token\n", v, (now() - t1) * 1000.0 / profile);
    }
    unsetenv("MIMO_PROF_SKIP");
    E::DestroySession(s);
    E::Shutdown();
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
