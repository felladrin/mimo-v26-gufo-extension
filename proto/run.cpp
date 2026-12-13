// Standalone driver for the engine (no Gufo): prefill a token file, then greedy decode.
// Usage: mimo_run MODEL.gguf TOKENS_FILE [--ctx N] [--ubatch N] [--cache-gib X] [--steps N] [--threads N] [--admit N]
// Prints "token ID: id=logprob ..." (top 5) per decode step for compare.py, timings on stderr.
#include "../src/engine.hpp"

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

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s MODEL TOKENS [opts]\n", argv[0]); return 2; }
  E::Options o;
  o.model_path = argv[1];
  int steps = 16, profile = 0;
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    if (k == "--ctx") o.context = atoi(argv[i + 1]);
    else if (k == "--ubatch") o.ubatch = atoi(argv[i + 1]);
    else if (k == "--cache-gib") o.expert_cache_gib = atof(argv[i + 1]);
    else if (k == "--steps") steps = atoi(argv[i + 1]);
    else if (k == "--threads") o.cpu_threads = atoi(argv[i + 1]);
    else if (k == "--admit") o.admit_per_layer = atoi(argv[i + 1]);
    else if (k == "--profile") profile = atoi(argv[i + 1]);
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  std::vector<int32_t> toks;
  std::ifstream f(argv[2]);
  for (int32_t t; f >> t;) toks.push_back(t);
  if (toks.empty()) { fprintf(stderr, "no tokens\n"); return 2; }
  try {
    E::Load(o);
    E::Session* s = E::CreateSession();
    const int ub = E::GetInfo().ubatch;
    double t0 = now();
    std::vector<float> lg;
    for (size_t a = 0; a < toks.size(); a += ub) {
      const size_t n = std::min<size_t>(ub, toks.size() - a);
      lg = E::Forward(s, std::span<const int32_t>(toks.data() + a, n), (int)a);
    }
    const double tp = now() - t0;
    fprintf(stderr, "prefill %zu tokens in %.2f s = %.2f tok/s\n", toks.size(), tp, toks.size() / tp);
    int p = (int)toks.size();
    double td = 0;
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
      if (st + 1 == steps) break;
      const int32_t next = idx[0];
      const double t1 = now();
      lg = E::Forward(s, std::span<const int32_t>(&next, 1), p++);
      td += now() - t1;
    }
    if (steps > 1) fprintf(stderr, "decode %d tokens in %.2f s = %.2f tok/s\n", steps - 1, td, (steps - 1) / td);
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
