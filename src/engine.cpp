// MiMo-V2.6-Flash engine: ggml (HIP) for the math and an own store for the routed experts.
//
// Reference graph: llama.cpp src/models/mimo2.cpp (MIT). Per layer: RMS norm, fused QKV
// projection (Q and K 192 wide, V 128), NeoX RoPE on the first 64 dimensions (base 1e7 on
// full-attention layers, 1e4 on sliding-window ones), attention (full, or a 128-position
// sliding window with per-head sinks), output projection scaled by value_scale, residual;
// then a dense SiLU FFN (layer 0) or 256 routed experts (sigmoid scores plus a selection bias,
// top 8, weights normalized), residual.
//
// Experts live in per-layer device slots. With a slot for every expert, a forward pass is one
// graph with no host round trip. With fewer slots, every layer stops after its router: decode
// computes the cached experts on the GPU and the missed ones on the CPU from the mapped GGUF,
// concurrently, and admits some misses into the slots; prefill copies the layer's routed
// experts into a staging area (cached ones from the slots, the rest from host areas that worker
// threads fill one layer ahead).

#include "engine.hpp"
#include "causal_mask.hpp"
#include "gguf_metadata.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "gguf.h"

#ifndef MIMO_STANDALONE
#include <gufo/ext/experimental/host_allocations.hpp>
#endif
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <regex>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define HIP_OK(x)                                                                        \
  do {                                                                                   \
    hipError_t e_ = (x);                                                                 \
    if (e_ != hipSuccess)                                                                \
      throw std::runtime_error(std::string("mimo-v26: HIP error ") +                     \
                               hipGetErrorString(e_) + " at " + __FILE__ + ":" +         \
                               std::to_string(__LINE__));                                \
  } while (0)

namespace gufo::models::mimo_v26::engine {

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] static void die(const std::string& m) { throw std::runtime_error("mimo-v26: " + m); }

// A failed GGML_ASSERT would otherwise print, walk the stack and fork gdb into the host process
// (ggml's own ggml_print_backtrace). This keeps the message and drops the debugger. It covers
// every ggml call the module makes: Load() runs before the vision encoder is built, and the
// host-side target links no ggml.
//
// An uncaught C++ exception still reaches the std::set_terminate handler ggml installs while it
// loads. That one is left alone on purpose: ggml chains only to whatever preceded it, so a
// handler here that skipped ggml's would also drop Gufo's own (serve_process.cpp
// ReportTerminationReason), trading the server's termination log for the fork.
static void abort_message(const char* message) { fprintf(stderr, "mimo-v26: %s\n", message); }

static int pad_to(int n, int m) { return (n + m - 1) / m * m; }

// ---------------------------------------------------------------------------------------------
// Model files

struct FileTensor {
  int file = -1;
  uint64_t offset = 0;  // absolute byte offset in that file
  size_t bytes = 0;
  ggml_type type;
  int64_t ne[4] = {1, 1, 1, 1};
};

static std::map<std::string, FileTensor> g_tensors;
static std::vector<int> g_fds;
static Config g_cfg;

static void open_model(const std::string& first, const std::string& mtp_path) {
  std::vector<std::string> shards;
  gguf_context* first_meta = nullptr;
  std::smatch m;
  if (std::regex_match(first, m, std::regex(R"((.*)-00001-of-(\d{5})\.gguf)"))) {
    const int n = std::stoi(m[2]);
    for (int i = 1; i <= n; ++i) {
      char buf[32];
      snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, n);
      shards.push_back(m[1].str() + buf);
    }
  } else {
    shards.push_back(first);
  }
  for (size_t si = 0; si < shards.size(); ++si) {
    ggml_context* meta = nullptr;
    gguf_init_params p = {true, &meta};
    gguf_context* g = gguf_init_from_file(shards[si].c_str(), p);
    if (!g) die("cannot read " + shards[si]);
    int fd = open(shards[si].c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + shards[si]);
    g_fds.push_back(fd);
    const size_t data = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
      const char* name = gguf_get_tensor_name(g, i);
      ggml_tensor* t = ggml_get_tensor(meta, name);
      FileTensor ft;
      ft.file = (int)si;
      ft.offset = data + gguf_get_tensor_offset(g, i);
      ft.bytes = gguf_get_tensor_size(g, i);
      ft.type = gguf_get_tensor_type(g, i);
      for (int d = 0; d < 4; ++d) ft.ne[d] = t->ne[d];
      g_tensors[name] = ft;
    }
    if (si == 0)
      first_meta = g;
    else
      gguf_free(g);
    ggml_free(meta);
  }
  std::string error;
  const auto cfg = ReadConfig(GgmlMetadata(first_meta, [](std::string_view name) {
                                auto it = g_tensors.find(std::string(name));
                                std::vector<std::uint64_t> dims;
                                if (it != g_tensors.end())
                                  for (int d = 0; d < 4; ++d) dims.push_back((uint64_t)it->second.ne[d]);
                                return dims;
                              }),
                              &error);
  gguf_free(first_meta);
  if (!cfg) die(error);
  g_cfg = *cfg;
  // the NextN layer's tensors from another GGUF (the sidecar), replacing the model file's copy
  if (!mtp_path.empty()) {
    const char* mf = mtp_path.c_str();
    ggml_context* meta = nullptr;
    gguf_context* g = gguf_init_from_file(mf, {true, &meta});
    if (!g) die(std::string("cannot read ") + mf);
    const int fd = open(mf, O_RDONLY);
    if (fd < 0) die(std::string("cannot open ") + mf);
    g_fds.push_back(fd);
    const std::string pre = "blk." + std::to_string(g_cfg.n_layer) + ".";
    const auto dims = [](const FileTensor& f) {
      return std::vector<std::uint64_t>{(uint64_t)f.ne[0], (uint64_t)f.ne[1], (uint64_t)f.ne[2], (uint64_t)f.ne[3]};
    };
    TensorShapes model_nextn, sidecar_nextn;
    for (const auto& [name, f] : g_tensors)
      if (name.rfind(pre, 0) == 0) model_nextn[name] = dims(f);
    std::map<std::string, FileTensor> merged;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
      const char* name = gguf_get_tensor_name(g, i);
      if (std::string(name).rfind(pre, 0) != 0) continue;
      ggml_tensor* t = ggml_get_tensor(meta, name);
      FileTensor f;
      f.file = (int)g_fds.size() - 1;
      f.offset = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i);
      f.bytes = gguf_get_tensor_size(g, i);
      f.type = gguf_get_tensor_type(g, i);
      for (int d = 0; d < 4; ++d) f.ne[d] = t->ne[d];
      sidecar_nextn[name] = dims(f);
      merged[name] = f;
    }
    gguf_free(g);
    ggml_free(meta);
    if (const std::string why = CheckNextnSidecar(g_cfg, model_nextn, sidecar_nextn); !why.empty())
      die(std::string("--mtp-gguf ") + mf + ": " + why);
    for (auto& [name, f] : merged) g_tensors[name] = f;
    fprintf(stderr, "mimo-v26: NextN layer from %s\n", mf);
  }
}

static const FileTensor& ft(const std::string& name) {
  auto it = g_tensors.find(name);
  if (it == g_tensors.end()) die("missing tensor " + name);
  return it->second;
}

static void pread_all(int fd, void* dst, size_t n, uint64_t off) {
  char* p = (char*)dst;
  while (n) {
    ssize_t r = pread(fd, p, n, (off_t)off);
    if (r <= 0) die("short read");
    p += r;
    n -= (size_t)r;
    off += (uint64_t)r;
  }
}

// ---------------------------------------------------------------------------------------------
// Pinned host memory the GPU reads. In the extension these are Gufo's long-term-pinned anonymous
// pages: hipHostMalloc pages stay movable, and each failed migration evicts the process's GPU
// queues (Gufo src/runtime/hip/host_allocations.hpp). The standalone driver uses hipHostMalloc.

#ifdef MIMO_STANDALONE
static std::vector<void*> g_pinned_list;
static hipError_t pinned_alloc(char** p, size_t n) {
  hipError_t e = hipHostMalloc((void**)p, n, hipHostMallocDefault);
  if (e == hipSuccess) g_pinned_list.push_back(*p);
  return e;
}
static void pinned_reset() {
  for (void* p : g_pinned_list) (void)hipHostFree(p);
  g_pinned_list.clear();
}
#else
static gufo::hip::HostAllocations g_pinned;
static hipError_t pinned_alloc(char** p, size_t n) { return g_pinned.Allocate(p, n); }
static void pinned_reset() { g_pinned.Reset(); }
#endif

// ---------------------------------------------------------------------------------------------
// Backend and resident weights

static ggml_backend_t g_be;

struct Layer {
  ggml_tensor *attn_norm, *wqkv, *wo, *sinks = nullptr, *ffn_norm;
  ggml_tensor *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;  // dense layer
  ggml_tensor *gate_inp = nullptr, *probs_b = nullptr;                      // router
  ggml_tensor *kc = nullptr, *vc = nullptr;  // the session's rows (set per Forward)
};

static ggml_tensor* g_tok_embd;
static bool g_mtp = false;  // the NextN layer is loaded (layer index n_layer)
static ggml_tensor *g_mtp_eh, *g_mtp_enorm, *g_mtp_hnorm, *g_mtp_head_norm;
static ggml_tensor* g_out_norm;
static ggml_tensor* g_output;
static std::vector<Layer> g_layers;

static ggml_context* g_wctx;
static std::vector<std::pair<ggml_tensor*, const FileTensor*>> g_wload;

static ggml_tensor* wt(const std::string& name) {
  const FileTensor& f = ft(name);
  ggml_tensor* t = ggml_new_tensor(g_wctx, f.type, 4, f.ne);
  ggml_set_name(t, name.c_str());
  g_wload.push_back({t, &f});
  return t;
}

static int g_ctx = 65536;
static int g_ctx_pad = 65536;  // full-attention rows, a multiple of 256 (flash attention's KV stride)
static size_t g_resident_bytes = 0, g_staging_bytes = 0;

static void upload(ggml_tensor* t, const FileTensor& f) {
  static std::vector<char> tmp(64ull << 20);
  size_t done = 0;
  while (done < f.bytes) {
    size_t n = std::min(tmp.size(), f.bytes - done);
    pread_all(g_fds[f.file], tmp.data(), n, f.offset + done);
    ggml_backend_tensor_set(t, tmp.data(), done, n);
    done += n;
  }
}

static void load_weights() {
  g_wctx = ggml_init({ggml_tensor_overhead() * 1024, nullptr, true});
  const Config& h = g_cfg;
  g_tok_embd = wt("token_embd.weight");
  g_out_norm = wt("output_norm.weight");
  g_output = wt("output.weight");
  g_layers.resize(h.n_layer);
  for (int l = 0; l < h.n_layer; ++l) {
    Layer& L = g_layers[l];
    const std::string p = "blk." + std::to_string(l) + ".";
    L.attn_norm = wt(p + "attn_norm.weight");
    L.wqkv = wt(p + "attn_qkv.weight");
    L.wo = wt(p + "attn_output.weight");
    if (h.swa[l]) L.sinks = wt(p + "attn_sinks.weight");
    L.ffn_norm = wt(p + "ffn_norm.weight");
    if (h.moe[l]) {
      L.gate_inp = wt(p + "ffn_gate_inp.weight");
      L.probs_b = wt(p + "exp_probs_b.bias");
    } else {
      L.ffn_gate = wt(p + "ffn_gate.weight");
      L.ffn_up = wt(p + "ffn_up.weight");
      L.ffn_down = wt(p + "ffn_down.weight");
    }
  }
  if (g_mtp) {
    // the first NextN layer drafts one token (llama.cpp's graph_mtp): it is appended as layer n_layer
    const int l = h.n_layer;
    g_cfg.n_head_kv.push_back(h.mtp_head_kv);
    g_cfg.swa.push_back(h.mtp_swa);
    g_cfg.moe.push_back(false);
    g_layers.resize(l + 1);
    Layer& L = g_layers[l];
    const std::string p = "blk." + std::to_string(l) + ".";
    L.attn_norm = wt(p + "attn_norm.weight");
    L.wqkv = wt(p + "attn_qkv.weight");
    L.wo = wt(p + "attn_output.weight");
    if (h.mtp_swa) L.sinks = wt(p + "attn_sinks.weight");
    L.ffn_norm = wt(p + "ffn_norm.weight");
    L.ffn_gate = wt(p + "ffn_gate.weight");
    L.ffn_up = wt(p + "ffn_up.weight");
    L.ffn_down = wt(p + "ffn_down.weight");
    // llama.cpp's graph_mtp uses these when present; this engine drafts with token_embd and output only
    for (const char* own : {"nextn.embed_tokens.weight", "nextn.shared_head_head.weight"})
      if (g_tensors.count(p + own))
        die(p + own + ": a NextN layer with its own embeddings or head is not supported; pass --mtp-draft 0");
    g_mtp_eh = wt(p + "nextn.eh_proj.weight");
    g_mtp_enorm = wt(p + "nextn.enorm.weight");
    g_mtp_hnorm = wt(p + "nextn.hnorm.weight");
    // llama.cpp's head-norm fallback: shared_head_norm, then layer_output_norm, then output_norm
    g_mtp_head_norm = g_tensors.count(p + "nextn.shared_head_norm.weight") ? wt(p + "nextn.shared_head_norm.weight")
                      : g_tensors.count(p + "layer_output_norm.weight")    ? wt(p + "layer_output_norm.weight")
                                                                           : g_out_norm;
  }
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g_wctx, g_be);
  if (!buf) die("cannot allocate resident weights");
  g_resident_bytes += ggml_backend_buffer_get_size(buf);
  fprintf(stderr, "mimo-v26: resident weights %.2f GiB\n", ggml_backend_buffer_get_size(buf) / 1073741824.0);
  for (auto& [t, f] : g_wload) upload(t, *f);
}

// ---------------------------------------------------------------------------------------------
// Expert store: per MoE layer `g_slots` device slots per piece. With every expert in a slot,
// slot e holds expert e for good. Otherwise there is also one staging area of a whole layer
// (prefill) filled from the slots and from two pinned host areas.

struct ExpertLayer {
  const FileTensor* f[3];      // gate, up, down
  size_t eb[3];                // bytes per expert per piece
  ggml_tensor* slot[3];        // [.., .., S] device slots
  ggml_tensor* stage[3];       // [.., .., n_expert] staging (aliases across layers)
  std::vector<int> slot_of;    // expert -> slot or -1
  std::vector<int> expert_of;  // slot -> expert or -1
  std::vector<double> score;   // per slot
};

static std::vector<ExpertLayer> g_ex;  // indexed by layer (the dense layer unused)
static int g_slots = 0;
static bool g_all = false;  // every expert resident

struct Stats {
  uint64_t uses = 0, hits = 0, bytes_read = 0;
  double io_wait = 0;
} g_st;

struct HostArea {
  char* mem = nullptr;
  size_t size = 0;
  int layer = -1;
  std::vector<int> experts;
  std::vector<size_t> pos;  // offset of expert e's pieces in mem, or SIZE_MAX
};

static HostArea g_host[2];
static char* g_one = nullptr;      // one expert, for misses read on the forward thread
static char* g_adm_one = nullptr;  // one expert, for the admission worker
static std::thread g_pref;

static size_t expert_bytes(const ExpertLayer& X) { return X.eb[0] + X.eb[1] + X.eb[2]; }

static void read_expert_into(const ExpertLayer& X, int e, char* dst) {
  size_t o = 0;
  for (int p = 0; p < 3; ++p) {
    pread_all(g_fds[X.f[p]->file], dst + o, X.eb[p], X.f[p]->offset + (uint64_t)e * X.eb[p]);
    o += X.eb[p];
  }
}

static void prefetch_start(int area, int layer, const std::vector<int>& experts) {
  if (g_pref.joinable()) g_pref.join();
  HostArea& A = g_host[area];
  A.layer = layer;
  A.experts = experts;
  g_pref = std::thread([&A, layer]() {
    const ExpertLayer& X = g_ex[layer];
    const size_t eb = expert_bytes(X);
    A.pos.assign(g_cfg.n_expert, SIZE_MAX);
    std::atomic<size_t> next{0};
    std::vector<std::thread> rd;
    for (int r = 0; r < 8; ++r)
      rd.emplace_back([&]() {
        for (size_t i; (i = next++) < A.experts.size();) read_expert_into(X, A.experts[i], A.mem + i * eb);
      });
    for (auto& t : rd) t.join();
    for (size_t i = 0; i < A.experts.size(); ++i) A.pos[A.experts[i]] = i * eb;
  });
}

static void prefetch_wait() {
  double t = now_s();
  if (g_pref.joinable()) g_pref.join();
  g_st.io_wait += now_s() - t;
}

static ggml_backend_buffer_t g_slot_buf, g_stage_buf;

static void init_experts(double cache_gib) {
  const Config& h = g_cfg;
  g_ex.resize(h.n_layer);
  size_t per_expert_max = 0, stage_max = 0, sum_eb = 0;
  static const char* const kPiece[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
  for (int l = 0; l < h.n_layer; ++l) {
    if (!h.moe[l]) continue;
    ExpertLayer& X = g_ex[l];
    const std::string p = "blk." + std::to_string(l) + ".";
    for (int i = 0; i < 3; ++i) {
      X.f[i] = &ft(p + kPiece[i] + ".weight");
      if (X.f[i]->ne[2] != h.n_expert || X.f[i]->bytes % h.n_expert) die(p + kPiece[i] + ": unexpected shape");
      if (ggml_needs_scale(X.f[i]->type)) die(p + kPiece[i] + ": expert types with weight scales are not supported");
      X.eb[i] = X.f[i]->bytes / h.n_expert;
    }
    per_expert_max = std::max(per_expert_max, expert_bytes(X));
    stage_max = std::max(stage_max, expert_bytes(X) * h.n_expert);
    sum_eb += expert_bytes(X);
  }
  const double want = cache_gib * 1073741824.0 / (double)sum_eb;
  g_slots = cache_gib <= 0 ? h.n_expert : std::max(h.n_expert_used, (int)std::min<double>(h.n_expert, want));
  g_all = g_slots == h.n_expert;
  ggml_context* sctx = ggml_init({ggml_tensor_overhead() * 512, nullptr, true});
  for (int l = 0; l < h.n_layer; ++l) {
    if (!h.moe[l]) continue;
    ExpertLayer& X = g_ex[l];
    for (int p = 0; p < 3; ++p)
      X.slot[p] = ggml_new_tensor_3d(sctx, X.f[p]->type, X.f[p]->ne[0], X.f[p]->ne[1], g_slots);
    X.slot_of.assign(h.n_expert, -1);
    X.expert_of.assign(g_slots, -1);
    X.score.assign(g_slots, 0.0);
  }
  g_slot_buf = ggml_backend_alloc_ctx_tensors(sctx, g_be);
  if (!g_slot_buf) die("cannot allocate the expert slots");
  if (g_all) {
    // every expert in its own slot, read once
    const double t = now_s();
    for (int l = 0; l < h.n_layer; ++l) {
      if (!h.moe[l]) continue;
      ExpertLayer& X = g_ex[l];
      for (int p = 0; p < 3; ++p) upload(X.slot[p], *X.f[p]);
      std::iota(X.slot_of.begin(), X.slot_of.end(), 0);
      std::iota(X.expert_of.begin(), X.expert_of.end(), 0);
    }
    fprintf(stderr, "mimo-v26: every expert resident: %.2f GiB in %.1f s\n",
            ggml_backend_buffer_get_size(g_slot_buf) / 1073741824.0, now_s() - t);
    return;
  }
  // one staging area sized for the largest layer, aliased by every layer (expert graphs run
  // synchronously), and two host areas so a worker reads the next layer while this one runs
  g_stage_buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(g_be), stage_max + 4096);
  if (!g_stage_buf) die("cannot allocate the staging area");
  char* base = (char*)ggml_backend_buffer_get_base(g_stage_buf);
  const size_t align = ggml_backend_buffer_get_alignment(g_stage_buf);
  ggml_context* tctx = ggml_init({ggml_tensor_overhead() * 512, nullptr, true});
  for (int l = 0; l < h.n_layer; ++l) {
    if (!h.moe[l]) continue;
    ExpertLayer& X = g_ex[l];
    size_t off = 0;
    for (int p = 0; p < 3; ++p) {
      X.stage[p] = ggml_new_tensor_3d(tctx, X.f[p]->type, X.f[p]->ne[0], X.f[p]->ne[1], h.n_expert);
      ggml_backend_tensor_alloc(g_stage_buf, X.stage[p], base + off);
      off += X.f[p]->bytes;
      off = (off + align - 1) / align * align;
    }
  }
  for (int a = 0; a < 2; ++a) {
    g_host[a].size = stage_max;
    HIP_OK(pinned_alloc(&g_host[a].mem, stage_max));
  }
  HIP_OK(pinned_alloc(&g_one, per_expert_max));
  HIP_OK(pinned_alloc(&g_adm_one, per_expert_max));
  g_staging_bytes = ggml_backend_buffer_get_size(g_stage_buf) + 2 * stage_max + 2 * per_expert_max;
  fprintf(stderr, "mimo-v26: expert cache: %d slots per layer (%.2f GiB), staging %.2f GiB, pinned host %.2f GiB\n",
          g_slots, ggml_backend_buffer_get_size(g_slot_buf) / 1073741824.0,
          ggml_backend_buffer_get_size(g_stage_buf) / 1073741824.0, 2 * stage_max / 1073741824.0);
}

static char* tdata(ggml_tensor* t, size_t off) { return (char*)t->data + off; }

// Small multi-token steps: make every routed expert resident in a slot; returns slot ids.
static void route_to_slots(int l, const std::vector<int32_t>& ids, std::vector<int32_t>& slot_ids) {
  ExpertLayer& X = g_ex[l];
  const int n = (int)ids.size();
  std::vector<char> need(g_cfg.n_expert, 0);
  for (int i = 0; i < n; ++i) need[ids[i]] = 1;
  std::vector<int> miss;
  for (int e = 0; e < g_cfg.n_expert; ++e) {
    if (!need[e]) continue;
    ++g_st.uses;
    if (X.slot_of[e] >= 0) {
      ++g_st.hits;
      X.score[X.slot_of[e]] = X.score[X.slot_of[e]] * 0.98 + 1.0;
    } else {
      miss.push_back(e);
    }
  }
  if (!miss.empty()) {
    std::vector<int> order(g_slots);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      bool fa = X.expert_of[a] < 0, fb = X.expert_of[b] < 0;
      if (fa != fb) return fa;
      return X.score[a] < X.score[b];
    });
    size_t vi = 0;
    const size_t eb = expert_bytes(X);
    if (g_pref.joinable()) die("expert slots filled during a sweep");
    char* tmp_data = g_host[0].mem;  // idle outside a sweep, holds a whole layer
    double t0 = now_s();
    std::atomic<size_t> next{0};
    std::vector<std::thread> rd;
    for (int r = 0; r < std::min<int>(8, (int)miss.size()); ++r)
      rd.emplace_back([&]() {
        for (size_t i; (i = next++) < miss.size();) read_expert_into(X, miss[i], tmp_data + i * eb);
      });
    for (auto& t : rd) t.join();
    g_st.io_wait += now_s() - t0;
    g_st.bytes_read += eb * miss.size();
    for (size_t i = 0; i < miss.size(); ++i) {
      int s;
      do {
        s = order[vi++];
      } while (X.expert_of[s] >= 0 && need[X.expert_of[s]]);
      if (X.expert_of[s] >= 0) X.slot_of[X.expert_of[s]] = -1;
      X.expert_of[s] = miss[i];
      X.slot_of[miss[i]] = s;
      X.score[s] = 1.0;
      size_t o = 0;
      for (int p = 0; p < 3; ++p) {
        HIP_OK(hipMemcpyAsync(tdata(X.slot[p], (size_t)s * X.eb[p]), tmp_data + i * eb + o, X.eb[p], hipMemcpyHostToDevice, 0));
        o += X.eb[p];
      }
    }
  }
  HIP_OK(hipDeviceSynchronize());
  slot_ids.resize(n);
  for (int i = 0; i < n; ++i) slot_ids[i] = X.slot_of[ids[i]];
}

// Prefill: fill the staging area with every routed expert (cached ones from the slots, the others
// from the prefetched host area), then admit the most used misses into the slots.
static void fill_staging(int l, const std::vector<int32_t>& ids, int host_area) {
  ExpertLayer& X = g_ex[l];
  std::vector<int> cnt(g_cfg.n_expert, 0);
  for (int32_t e : ids) cnt[e]++;
  HostArea* H = host_area >= 0 ? &g_host[host_area] : nullptr;
  if (H) {
    prefetch_wait();
    if (H->layer != l) die("prefetch area holds the wrong layer");
  }
  std::vector<int> misses;
  for (int e = 0; e < g_cfg.n_expert; ++e) {
    if (!cnt[e]) continue;
    ++g_st.uses;
    if (X.slot_of[e] >= 0) {
      ++g_st.hits;
      const int s = X.slot_of[e];
      for (int p = 0; p < 3; ++p)
        HIP_OK(hipMemcpyAsync(tdata(X.stage[p], (size_t)e * X.eb[p]), tdata(X.slot[p], (size_t)s * X.eb[p]), X.eb[p],
                              hipMemcpyDeviceToDevice, 0));
      X.score[s] = X.score[s] * 0.98 + std::min(cnt[e], 64) / 16.0;
    } else {
      if (!H || H->pos[e] == SIZE_MAX) {
        read_expert_into(X, e, g_one);
        size_t o = 0;
        for (int p = 0; p < 3; ++p) {
          HIP_OK(hipMemcpy(tdata(X.stage[p], (size_t)e * X.eb[p]), g_one + o, X.eb[p], hipMemcpyHostToDevice));
          o += X.eb[p];
        }
      } else {
        size_t o = H->pos[e];
        for (int p = 0; p < 3; ++p) {
          HIP_OK(hipMemcpyAsync(tdata(X.stage[p], (size_t)e * X.eb[p]), H->mem + o, X.eb[p], hipMemcpyHostToDevice, 0));
          o += X.eb[p];
        }
      }
      misses.push_back(e);
    }
  }
  HIP_OK(hipDeviceSynchronize());
  g_st.bytes_read += misses.size() * expert_bytes(X);
  std::sort(misses.begin(), misses.end(), [&](int x, int y) { return cnt[x] > cnt[y]; });
  for (int e : misses) {
    int victim = -1;
    double best = 1e300;
    for (int s = 0; s < g_slots; ++s) {
      if (X.expert_of[s] < 0) { victim = s; best = -1; break; }
      if (X.score[s] < best) { best = X.score[s]; victim = s; }
    }
    const double sc = std::min(cnt[e], 64) / 16.0;
    if (best >= 0 && best >= sc) break;
    if (X.expert_of[victim] >= 0) X.slot_of[X.expert_of[victim]] = -1;
    X.expert_of[victim] = e;
    X.slot_of[e] = victim;
    X.score[victim] = sc;
    for (int p = 0; p < 3; ++p)
      HIP_OK(hipMemcpyAsync(tdata(X.slot[p], (size_t)victim * X.eb[p]), tdata(X.stage[p], (size_t)e * X.eb[p]), X.eb[p],
                            hipMemcpyDeviceToDevice, 0));
  }
  HIP_OK(hipDeviceSynchronize());
}

static std::vector<int> uncached(int l) {
  std::vector<int> v;
  for (int e = 0; e < g_cfg.n_expert; ++e)
    if (g_ex[l].slot_of[e] < 0) v.push_back(e);
  return v;
}

// ---------------------------------------------------------------------------------------------
// Persistent activations and the sliding-window mask

static ggml_tensor *g_x, *g_ffn_inp, *g_cur, *g_w, *g_swa_mask;
static ggml_tensor* g_hid;  // last-layer hidden rows of the latest resident forward (MTP input)
static int g_tmax = 8192;

// Sliding-window attention runs over query chunks of kSwaQ tokens; chunk c attends to the
// rows [c*kSwaQ, c*kSwaQ + Lk) of [ring (window rows) | new keys | zero padding].
static constexpr int kSwaQ = 256;
// Full-attention queries per flash-attention call (bounds the causal mask).
static constexpr int kFullQ = 2048;
// HIP launches some row-wise kernels (argsort, top-k, get_rows over routes, mul_mat_id) with
// one grid row per row or route, at most 65535: per-token expert ops run over this many tokens.
static constexpr int kRowChunk = 4096;

static void init_acts() {
  const Config& h = g_cfg;
  ggml_context* c = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
  g_x = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, g_tmax);
  g_ffn_inp = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, g_tmax);
  g_cur = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, g_tmax);
  g_w = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, h.n_expert_used, g_tmax);
  g_hid = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, g_tmax);
  // largest mask: Lk <= pad256(kSwaQ + window) rows per query, queries padded to kSwaQ
  const int64_t lk_max = std::max(pad_to(kSwaQ + h.n_swa, 256), pad_to(h.n_swa + 1, 256));
  g_swa_mask = ggml_new_tensor_1d(c, GGML_TYPE_F16, lk_max * pad_to(g_tmax, kSwaQ));
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, g_be);
  if (!buf) die("cannot allocate activations");
  g_resident_bytes += ggml_backend_buffer_get_size(buf);
}

static ggml_tensor* cols(ggml_context* c, ggml_tensor* t, int T, int t0 = 0) {
  if (ggml_n_dims(t) <= 2) return ggml_view_2d(c, t, t->ne[0], T, t->nb[1], (size_t)t0 * t->nb[1]);
  return ggml_view_3d(c, t, t->ne[0], t->ne[1], T, t->nb[1], t->nb[2], (size_t)t0 * t->nb[2]);
}

static ggml_tensor* norm(ggml_context* c, ggml_tensor* x, ggml_tensor* w) {
  return ggml_mul(c, ggml_rms_norm(c, x, g_cfg.rms_eps), w);
}

// A graph under construction with its host inputs.
struct G {
  ggml_context* c = nullptr;
  ggml_cgraph* gf = nullptr;
  std::vector<std::pair<ggml_tensor*, std::vector<char>>> inputs;
  explicit G(size_t nodes = 8192, std::vector<char>* arena = nullptr) {
    const size_t size = ggml_tensor_overhead() * nodes * 2 + ggml_graph_overhead_custom(nodes, false);
    // A reused arena puts every tensor of an identically built graph at the same address, which the
    // HIP backend needs to replay its captured graph (it compares whole tensor structs).
    if (arena && arena->size() < size) arena->resize(size);
    c = ggml_init({size, arena ? arena->data() : nullptr, true});
    gf = ggml_new_graph_custom(c, nodes, false);
  }
  ~G() { ggml_free(c); }
  template <class T>
  ggml_tensor* in(ggml_type type, std::vector<int64_t> ne, const std::vector<T>& data) {
    ggml_tensor* t = ggml_new_tensor(c, type, (int)ne.size(), ne.data());
    ggml_set_input(t);
    std::vector<char> b(data.size() * sizeof(T));
    memcpy(b.data(), data.data(), b.size());
    if (b.size() != ggml_nbytes(t)) die("input size mismatch");
    inputs.push_back({t, std::move(b)});
    return t;
  }
  void expand(ggml_tensor* t) { ggml_build_forward_expand(gf, t); }
};

static ggml_gallocr_t g_alloc;
static bool g_reserve_only = false;  // reserve_compute(): size the buffer for the graph, compute nothing

static void run_async(G& g) {
  if (g_reserve_only) {
    if (!ggml_gallocr_reserve(g_alloc, g.gf)) die("cannot allocate the compute buffer");
    return;
  }
  if (!ggml_gallocr_alloc_graph(g_alloc, g.gf)) die("graph allocation failed");
  for (auto& [t, b] : g.inputs) ggml_backend_tensor_set(t, b.data(), 0, b.size());
  if (ggml_backend_graph_compute_async(g_be, g.gf) != GGML_STATUS_SUCCESS) die("graph compute failed");
}

static void run(G& g) {
  run_async(g);
  ggml_backend_synchronize(g_be);
}

// ---------------------------------------------------------------------------------------------
// Hybrid decode: routed experts that are not in a slot are computed on the CPU from the mapped
// model files while the GPU computes the cached ones; on a unified-memory machine this reads
// each missed expert once instead of copying it.

static ggml_backend_t g_cpu;
static ggml_gallocr_t g_cpu_alloc;
static std::vector<char*> g_maps;
static std::vector<std::array<ggml_tensor*, 3>> g_cpu_ex;  // per layer: gate, up, down in the maps

static void init_cpu_experts(int threads) {
  g_cpu = ggml_backend_cpu_init();
  if (!g_cpu) die("no CPU backend");
  ggml_backend_cpu_set_n_threads(g_cpu, threads > 0 ? threads : (int)std::max(4u, std::thread::hardware_concurrency() / 2));
  g_cpu_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_cpu));
  std::vector<ggml_backend_buffer_t> bufs;
  for (int fd : g_fds) {
    struct stat st;
    if (fstat(fd, &st) != 0) die("fstat failed");
    void* m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) die("mmap failed");
    g_maps.push_back((char*)m);
    bufs.push_back(ggml_backend_cpu_buffer_from_ptr(m, (size_t)st.st_size));
  }
  ggml_context* c = ggml_init({ggml_tensor_overhead() * 512, nullptr, true});
  g_cpu_ex.assign(g_cfg.n_layer, {nullptr, nullptr, nullptr});
  for (int l = 0; l < g_cfg.n_layer; ++l) {
    if (!g_cfg.moe[l]) continue;
    for (int p = 0; p < 3; ++p) {
      const FileTensor* f = g_ex[l].f[p];
      ggml_tensor* t = ggml_new_tensor_3d(c, f->type, f->ne[0], f->ne[1], f->ne[2]);
      if (ggml_backend_tensor_alloc(bufs[f->file], t, g_maps[f->file] + f->offset) != GGML_STATUS_SUCCESS)
        die("cannot map an expert tensor");
      g_cpu_ex[l][p] = t;
    }
  }
}

static void run_cpu(G& g) {
  if (!ggml_gallocr_alloc_graph(g_cpu_alloc, g.gf)) die("CPU graph allocation failed");
  for (auto& [t, b] : g.inputs) ggml_backend_tensor_set(t, b.data(), 0, b.size());
  if (ggml_backend_graph_compute(g_cpu, g.gf) != GGML_STATUS_SUCCESS) die("CPU graph compute failed");
}

// Decode-time admission: after a layer's experts ran, a worker copies some experts the CPU just
// computed (now in the page cache) into the weakest unused slots of that layer. A layer's copies
// finish before that layer's next expert graph (admit_wait).
struct Admission {
  int layer, expert, slot;
};
static std::mutex g_adm_mu;
static std::condition_variable g_adm_cv;
static std::vector<Admission> g_adm_queue;
static std::vector<int> g_adm_pending;
static bool g_adm_stop = false;
static std::thread g_adm_thread;
static hipStream_t g_adm_stream;
static int g_adm_per_layer = Options{}.admit_per_layer;

static void admit_worker() {
  HIP_OK(hipSetDevice(0));
  for (;;) {
    Admission a;
    {
      std::unique_lock<std::mutex> lk(g_adm_mu);
      g_adm_cv.wait(lk, [] { return g_adm_stop || !g_adm_queue.empty(); });
      if (g_adm_stop && g_adm_queue.empty()) return;
      a = g_adm_queue.front();
      g_adm_queue.erase(g_adm_queue.begin());
    }
    ExpertLayer& X = g_ex[a.layer];
    // through a pinned buffer: a copy straight from the mapping lets HIP register file-backed pages
    size_t o = 0;
    for (int p = 0; p < 3; ++p) {
      const FileTensor* f = X.f[p];
      std::memcpy(g_adm_one + o, g_maps[f->file] + f->offset + (uint64_t)a.expert * X.eb[p], X.eb[p]);
      HIP_OK(hipMemcpyAsync(tdata(X.slot[p], (size_t)a.slot * X.eb[p]), g_adm_one + o, X.eb[p], hipMemcpyHostToDevice,
                            g_adm_stream));
      o += X.eb[p];
    }
    HIP_OK(hipStreamSynchronize(g_adm_stream));
    {
      std::lock_guard<std::mutex> lk(g_adm_mu);
      --g_adm_pending[a.layer];
    }
    g_adm_cv.notify_all();
  }
}

static double g_t_admit = 0;
static void admit_wait(int l) {
  const double t = now_s();
  std::unique_lock<std::mutex> lk(g_adm_mu);
  g_adm_cv.wait(lk, [l] { return g_adm_pending[l] == 0; });
  g_t_admit += now_s() - t;
}

static void admit_init() {
  g_adm_pending.assign(g_cfg.n_layer, 0);
  HIP_OK(hipStreamCreateWithFlags(&g_adm_stream, hipStreamNonBlocking));
  g_adm_thread = std::thread(admit_worker);
}

// MIMO_PROF_SKIP (profiling only; outputs are wrong): bit 1 skips the routed experts (router kept),
// 2 the router too, 4 the whole attention block, 8 sliding-window flash attention only (projections kept),
// 16 the LM head, 32 full-attention flash attention only. It applies to single-token steps; MIMO_PROF_SKIP_PREFILL
// applies bits 1, 2, 4 and 16 to longer steps. Only the standalone driver reads them (--profile and --pprofile set
// them per variant); in the extension an inherited variable must not corrupt what the server returns.
#ifdef MIMO_STANDALONE
static int prof_skip(bool prefill = false) {
  const char* e = getenv(prefill ? "MIMO_PROF_SKIP_PREFILL" : "MIMO_PROF_SKIP");
  return e ? atoi(e) : 0;
}
#else
static constexpr int prof_skip(bool = false) { return 0; }
#endif

// ---------------------------------------------------------------------------------------------
// Layer pieces

struct Step {
  int p0 = 0, T = 0;
  std::vector<int32_t> pos;
  // sliding-window chunking (the mask lives in g_swa_mask, set once per step)
  int qc = 0, nchunk = 0, lk = 0;
};

// Sliding-window rings hold ring_rows() positions (position p in slot p % kRing): the window plus room, a
// multiple of 256 so decode attends over the ring itself (flash attention's KV stride).
static int ring_rows() { return pad_to(g_cfg.n_swa + 1, 256); }

static void plan_swa(Step& s) {
  const int W = g_cfg.n_swa;
  if (s.T == 1) {
    // decode: the new key goes to slot p0 % R first, then the query attends over the whole ring, so
    // the graph keeps its shape from token to token (HIP graph replay). Slot r holds position
    // p0 - ((p0 - r) mod R): visible when it is not negative and within the window.
    const int R = ring_rows();
    s.qc = 1;
    s.nchunk = 1;
    s.lk = R;
    std::vector<ggml_fp16_t> m(R, ggml_fp32_to_fp16(-INFINITY));
    for (int r = 0; r < R; ++r) {
      const int back = ((s.p0 - r) % R + R) % R;
      if (back < W && s.p0 - back >= 0) m[r] = ggml_fp32_to_fp16(0.0f);
    }
    ggml_backend_tensor_set(g_swa_mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
    return;
  }
  s.qc = std::min(kSwaQ, s.T);
  s.nchunk = (s.T + s.qc - 1) / s.qc;
  s.lk = pad_to(s.qc + W, 256);
  // key row r of chunk c is row c*qc + r of [ring | new | padding]: position p0 - W + c*qc + r
  // for rows below W + T. Query i of chunk c is position p0 + c*qc + i.
  std::vector<ggml_fp16_t> m((size_t)s.lk * s.qc * s.nchunk);
  const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
  for (int c = 0; c < s.nchunk; ++c)
    for (int i = 0; i < s.qc; ++i)
      for (int r = 0; r < s.lk; ++r) {
        const int row = c * s.qc + r;
        const int kp = s.p0 - W + row, qp = s.p0 + c * s.qc + i;
        const bool ok = row < W + s.T && kp >= 0 && kp <= qp && qp - kp < W;
        m[((size_t)c * s.qc + i) * s.lk + r] = ok ? zero : ninf;
      }
  ggml_backend_tensor_set(g_swa_mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
}

// Attention block of layer l over the step's tokens: returns ffn_inp = x + value_scale * attn.
static ggml_tensor* attention(G& g, int l, const Step& s, ggml_tensor* x, ggml_tensor* pos, bool no_fa = false) {
  const Config& h = g_cfg;
  Layer& L = g_layers[l];
  ggml_context* c = g.c;
  const int T = s.T, Dk = h.head_k, Dv = h.head_v, H = h.n_head, Hk = h.n_head_kv[l];
  ggml_tensor* cur = norm(c, x, L.attn_norm);
  ggml_tensor* qkv = ggml_mul_mat(c, L.wqkv, cur);
  const size_t es = ggml_element_size(qkv);
  ggml_tensor* q = ggml_view_3d(c, qkv, Dk, H, T, Dk * es, qkv->nb[1], 0);
  ggml_tensor* k = ggml_view_3d(c, qkv, Dk, Hk, T, Dk * es, qkv->nb[1], (size_t)H * Dk * es);
  ggml_tensor* v = ggml_view_3d(c, qkv, Dv, Hk, T, Dv * es, qkv->nb[1], (size_t)(H + Hk) * Dk * es);
  const float base = h.swa[l] ? h.rope_base_swa : h.rope_base;
  q = ggml_rope_ext(c, q, pos, nullptr, h.n_rot, GGML_ROPE_TYPE_NEOX, h.n_ctx_train, base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
  k = ggml_rope_ext(c, k, pos, nullptr, h.n_rot, GGML_ROPE_TYPE_NEOX, h.n_ctx_train, base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
  const float scale = 1.0f / sqrtf((float)Dk);
  ggml_tensor* o;
  if (!h.swa[l]) {
    // write the new rows (by index, so a decode graph keeps its shape), then attend in query chunks
    // over every position up to the chunk's end
    ggml_tensor* at = g.in(GGML_TYPE_I32, {T}, s.pos);
    g.expand(ggml_set_rows(c, ggml_reshape_2d(c, L.kc, (int64_t)Dk * Hk, L.kc->ne[2]), ggml_reshape_2d(c, k, (int64_t)Dk * Hk, T), at));
    g.expand(ggml_set_rows(c, ggml_reshape_2d(c, L.vc, (int64_t)Dv * Hk, L.vc->ne[2]),
                           ggml_view_2d(c, qkv, (int64_t)Dv * Hk, T, qkv->nb[1], (size_t)(H + Hk) * Dk * es), at));
    // MIMO_PROF_SKIP bit 32 replaces decode's attention with zeros. The loop runs on its own flag: o is set after the
    // first chunk, so a test of o would stop a pass of more than kFullQ tokens there.
    const bool skip_fa = T == 1 && (prof_skip() & 32);
    o = skip_fa ? ggml_scale(c, ggml_cont(c, ggml_view_2d(c, qkv, (int64_t)Dv * H, 1, qkv->nb[1], 0)), 0.0f) : nullptr;
    for (int a = 0; a < T && !skip_fa; a += kFullQ) {
      const int n = std::min(kFullQ, T - a);
      const int nkv = pad_to(s.p0 + a + n, 256);
      ggml_tensor* qc = ggml_permute(c, ggml_view_3d(c, q, Dk, H, n, q->nb[1], q->nb[2], (size_t)a * q->nb[2]), 0, 2, 1, 3);
      ggml_tensor* kv = ggml_view_3d(c, L.kc, Dk, nkv, Hk, L.kc->nb[2], L.kc->nb[1], 0);
      ggml_tensor* vv = ggml_view_3d(c, L.vc, Dv, nkv, Hk, L.vc->nb[2], L.vc->nb[1], 0);
      // causal mask: key j visible to query i iff j <= p0 + a + i
      ggml_tensor* mask;
      if (T == 1) {
        std::vector<ggml_fp16_t> m(nkv, ggml_fp32_to_fp16(-INFINITY));
        for (int j = 0; j <= s.p0; ++j) m[j] = ggml_fp32_to_fp16(0.0f);
        mask = g.in(GGML_TYPE_F16, {nkv, 1}, m);
      } else {
        mask = causal_mask(c, s.p0 + a, n, nkv);
      }
      ggml_tensor* oc = ggml_flash_attn_ext(c, qc, kv, vv, mask, scale, 0.0f, 0.0f);
      ggml_prec_set_acc(oc, GGML_PREC_F32);
      oc = ggml_reshape_2d(c, oc, Dv * H, n);
      o = o ? ggml_concat(c, o, oc, 1) : oc;
    }
  } else if (T == 1 && no_fa) {
    o = ggml_scale(c, ggml_cont(c, ggml_view_2d(c, qkv, (int64_t)Dv * H, 1, qkv->nb[1], 0)), 0.0f);
  } else if (T == 1) {
    // decode: write the new row to slot p0 % R, then attend over the ring (mask from plan_swa)
    const int R = ring_rows();
    ggml_tensor* slot = g.in(GGML_TYPE_I32, {1}, std::vector<int32_t>{s.p0 % R});
    g.expand(ggml_set_rows(c, ggml_reshape_2d(c, L.kc, (int64_t)Dk * Hk, R), ggml_reshape_2d(c, k, (int64_t)Dk * Hk, 1), slot));
    g.expand(ggml_set_rows(c, ggml_reshape_2d(c, L.vc, (int64_t)Dv * Hk, R),
                           ggml_view_2d(c, qkv, (int64_t)Dv * Hk, 1, qkv->nb[1], (size_t)(H + Hk) * Dk * es), slot));
    ggml_tensor* kw = ggml_view_3d(c, L.kc, Dk, R, Hk, L.kc->nb[2], L.kc->nb[1], 0);
    ggml_tensor* vw = ggml_view_3d(c, L.vc, Dv, R, Hk, L.vc->nb[2], L.vc->nb[1], 0);
    ggml_tensor* qp = ggml_permute(c, q, 0, 2, 1, 3);  // [Dk, 1, H]
    ggml_tensor* mask = ggml_view_2d(c, g_swa_mask, R, 1, (size_t)R * 2, 0);
    o = ggml_flash_attn_ext(c, qp, kw, vw, mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sinks(o, L.sinks);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_reshape_2d(c, o, Dv * H, 1);
  } else {
    const int W = h.n_swa, qc = s.qc, nch = s.nchunk, lk = s.lk;
    const int N = (nch - 1) * qc + lk;  // rows of [ring | new | padding]
    const int R = ring_rows();
    const int s0 = ((s.p0 - W) % R + R) % R;  // slot of position p0 - W
    const int w1 = std::min(W, R - s0);
    // the window in position order (positions p0-W .. p0-1)
    auto ring = [&](ggml_tensor* rc, int D) {
      ggml_tensor* a = ggml_view_3d(c, rc, D, Hk, w1, rc->nb[1], rc->nb[2], (size_t)s0 * rc->nb[2]);
      ggml_tensor* r = ggml_cast(c, a, GGML_TYPE_F32);
      if (w1 < W)
        r = ggml_concat(c, r, ggml_cast(c, ggml_view_3d(c, rc, D, Hk, W - w1, rc->nb[1], rc->nb[2], 0), GGML_TYPE_F32), 2);
      return r;
    };
    auto all_rows = [&](ggml_tensor* rc, ggml_tensor* nw, int D) {
      ggml_tensor* a = ggml_concat(c, ring(rc, D), ggml_cont(c, nw), 2);
      const int npad = N - W - T;
      if (npad > 0) a = ggml_concat(c, a, ggml_fill(c, ggml_new_tensor_3d(c, GGML_TYPE_F32, D, Hk, npad), 0.0f), 2);
      return ggml_cast(c, a, GGML_TYPE_F16);  // [D, Hk, N]
    };
    ggml_tensor* ka = all_rows(L.kc, k, Dk);
    ggml_tensor* va = all_rows(L.vc, v, Dv);
    // overlapping chunk windows: [D, lk rows, Hk, nch], chunk c starting at row c*qc
    ggml_tensor* kw = ggml_view_4d(c, ka, Dk, lk, Hk, nch, ka->nb[2], ka->nb[1], (size_t)qc * ka->nb[2], 0);
    ggml_tensor* vw = ggml_view_4d(c, va, Dv, lk, Hk, nch, va->nb[2], va->nb[1], (size_t)qc * va->nb[2], 0);
    ggml_tensor* qp = q;
    if (nch * qc != T) qp = ggml_pad_ext(c, ggml_cont(c, q), 0, 0, 0, 0, 0, nch * qc - T, 0, 0);
    qp = ggml_permute(c, ggml_reshape_4d(c, qp, Dk, H, qc, nch), 0, 2, 1, 3);  // [Dk, qc, H, nch]
    ggml_tensor* mask = ggml_view_4d(c, g_swa_mask, lk, qc, 1, nch, (size_t)lk * 2, (size_t)lk * qc * 2, (size_t)lk * qc * 2, 0);
    o = ggml_flash_attn_ext(c, qp, kw, vw, mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sinks(o, L.sinks);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_reshape_2d(c, o, Dv * H, qc * nch);
    if (qc * nch != T) o = ggml_view_2d(c, o, Dv * H, T, o->nb[1], 0);
    // keep the last W positions in the ring, taken from the rows above so the writes follow the reads
    const int n = std::min(T, W);
    const int first = W + T - n;  // row in [ring | new] of position p0 + T - n
    const int sa = (s.p0 + T - n) % R;
    const int n1 = std::min(n, R - sa);
    for (int part = 0; part < 2; ++part) {
      ggml_tensor* src = part ? va : ka;
      ggml_tensor* rc = part ? L.vc : L.kc;
      const int D = part ? Dv : Dk;
      g.expand(ggml_cpy(c, ggml_view_3d(c, src, D, Hk, n1, src->nb[1], src->nb[2], (size_t)first * src->nb[2]),
                        ggml_view_3d(c, rc, D, Hk, n1, rc->nb[1], rc->nb[2], (size_t)sa * rc->nb[2])));
      if (n > n1)
        g.expand(ggml_cpy(c, ggml_view_3d(c, src, D, Hk, n - n1, src->nb[1], src->nb[2], (size_t)(first + n1) * src->nb[2]),
                          ggml_view_3d(c, rc, D, Hk, n - n1, rc->nb[1], rc->nb[2], 0)));
    }
  }
  ggml_tensor* out = ggml_mul_mat(c, L.wo, o);
  if (h.v_scale != 1.0f) out = ggml_scale(c, out, h.v_scale);
  return ggml_add(c, out, x);
}

static ggml_tensor* dense_ffn(G& g, int l, ggml_tensor* cur) {
  Layer& L = g_layers[l];
  ggml_tensor* up = ggml_mul_mat(g.c, L.ffn_up, cur);
  ggml_tensor* gate = ggml_mul_mat(g.c, L.ffn_gate, cur);
  return ggml_mul_mat(g.c, L.ffn_down, ggml_swiglu_split(g.c, gate, up));
}

// Router over tokens [t0, t0+tc) of `cur`: expert ids [8, tc] (contiguous) and weights [1, 8, tc].
// `host_ids`: the ids are read on the host, so they are made contiguous; otherwise they stay the top-k view,
// which keeps the pattern HIP fuses into one top-k MoE kernel.
static void router(G& g, int l, ggml_tensor* cur, ggml_tensor** ids_out, ggml_tensor** w_out, bool host_ids) {
  const Config& h = g_cfg;
  Layer& L = g_layers[l];
  ggml_context* c = g.c;
  const int64_t tc = cur->ne[1];
  ggml_tensor* probs = ggml_sigmoid(c, ggml_mul_mat(c, L.gate_inp, cur));  // [256, tc]
  // top-k results are views of the full sort; make them contiguous before reading them on the host
  ggml_tensor* ids = ggml_argsort_top_k(c, ggml_add(c, probs, L.probs_b), h.n_expert_used);
  if (host_ids) ids = ggml_cont(c, ids);
  ggml_tensor* w = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, h.n_expert, tc), ids);  // [1, 8, tc]
  w = ggml_reshape_2d(c, w, h.n_expert_used, tc);
  w = ggml_div(c, w, ggml_clamp(c, ggml_sum_rows(c, w), 6.103515625e-5f, INFINITY));
  *ids_out = ids;
  *w_out = ggml_reshape_3d(c, w, 1, h.n_expert_used, tc);
  // expanded here, as llama.cpp does, so the router's nodes stay adjacent in the graph and HIP runs them as one
  // fused top-k kernel; expanded later through the expert matmuls, the ids come first and the pattern breaks
  g.expand(*w_out);
}

// Routed experts from `exps` (slots or staging) for tc tokens; returns the weighted sum [n_embd, tc].
static ggml_tensor* experts(G& g, ggml_tensor* const exps[3], ggml_tensor* cur, ggml_tensor* ids, ggml_tensor* w) {
  const Config& h = g_cfg;
  ggml_context* c = g.c;
  const int64_t tc = cur->ne[1];
  ggml_tensor* cur3 = ggml_reshape_3d(c, cur, h.n_embd, 1, tc);
  ggml_tensor* up = ggml_mul_mat_id(c, exps[1], cur3, ids);  // [n_ff_exp, 8, tc]
  ggml_tensor* gate = ggml_mul_mat_id(c, exps[0], cur3, ids);
  ggml_tensor* down = ggml_mul_mat_id(c, exps[2], ggml_swiglu_split(c, gate, up), ids);  // [n_embd, 8, tc]
  down = ggml_mul(c, down, w);
  ggml_tensor* moe = nullptr;
  for (int i = 0; i < h.n_expert_used; ++i) {
    ggml_tensor* vi = ggml_view_2d(c, down, h.n_embd, tc, down->nb[2], (size_t)i * down->nb[1]);
    moe = moe ? ggml_add(c, moe, vi) : vi;
  }
  return moe;
}

// ---------------------------------------------------------------------------------------------
// One forward step over T tokens at positions p0..p0+T-1; returns last-token logits.

// Prefill steps of at least this many tokens prefetch every uncached expert of the next layer
// instead of reading their misses on the forward thread (the MiniMax extension measured the
// crossover between 64 and 100 tokens).
static int g_sweep = 100;
static double g_t_attn = 0, g_t_cpu = 0, g_t_moe = 0;

// MIMO_ROUTE_DIR: append every step's routed experts to routes.bin (records of int32: p0, T, layer, then
// T*8 expert ids), for offline expert-cache simulations. The append has no bound, so only the
// standalone driver reads it; in the module an inherited variable would grow a file forever.
#ifdef MIMO_STANDALONE
static FILE* route_file() {
  static FILE* f = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    if (const char* d = getenv("MIMO_ROUTE_DIR")) {
      f = fopen((std::string(d) + "/routes.bin").c_str(), "ab");
      if (!f) die(std::string("cannot open the route log in ") + d);
    }
  }
  return f;
}
#else
static constexpr FILE* route_file() { return nullptr; }
#endif
static void log_routes(int p0, int T, int l, const int32_t* ids) {
  FILE* f = route_file();
  if (!f) return;
  const int32_t head[3] = {p0, T, l};
  fwrite(head, 4, 3, f);
  fwrite(ids, 4, (size_t)T * g_cfg.n_expert_used, f);
  fflush(f);
}

static ggml_tensor* logits_of(G& g, ggml_tensor* last) {
  ggml_tensor* lg = ggml_mul_mat(g.c, g_output, norm(g.c, last, g_out_norm));
  ggml_set_output(lg);
  g.expand(lg);
  return lg;
}

static std::vector<float> read_logits(ggml_tensor* lg) {
  std::vector<float> out(g_cfg.n_vocab);
  ggml_backend_tensor_get(lg, out.data(), 0, out.size() * 4);
  return out;
}

// Every expert resident: the whole step is one graph.
static std::vector<float> forward_resident(const Step& s, const std::vector<int32_t>& toks, std::span<const InputRows> rows,
                                           int n_logits) {
  const Config& h = g_cfg;
  const int T = s.T;
  static std::vector<char> decode_arena;
  G g(32768, T <= 2 ? &decode_arena : nullptr);
  ggml_context* c = g.c;
  ggml_tensor* x;
  if (rows.empty()) {
    x = ggml_get_rows(c, g_tok_embd, g.in(GGML_TYPE_I32, {T}, toks));
  } else {
    // image rows replace their placeholders' embeddings: write the embeddings, then the rows
    G e;
    e.expand(ggml_cpy(e.c, ggml_get_rows(e.c, g_tok_embd, e.in(GGML_TYPE_I32, {T}, toks)), cols(e.c, g_x, T)));
    run(e);
    for (const InputRows& r : rows)
      ggml_backend_tensor_set(g_x, r.rows, (size_t)r.first * g_x->nb[1], (size_t)r.count * h.n_embd * sizeof(float));
    x = cols(c, g_x, T);
  }
  const int skip = T == 1 ? prof_skip() : prof_skip(true);
  ggml_tensor* pos = (skip & 4) ? nullptr : g.in(GGML_TYPE_I32, {T}, s.pos);
  std::vector<std::pair<int, ggml_tensor*>> logged;  // (layer, ids chunk) when routes are logged
  for (int l = 0; l < h.n_layer; ++l) {
    ggml_tensor* ffn_inp = (skip & 4) ? x : attention(g, l, s, x, pos, (skip & 8) != 0);
    ggml_tensor* cur = norm(c, ffn_inp, g_layers[l].ffn_norm);
    if (!h.moe[l]) {
      x = ggml_add(c, dense_ffn(g, l, cur), ffn_inp);
      continue;
    }
    if (skip & 2) {
      x = ggml_add(c, ggml_scale(c, cur, 0.0f), ffn_inp);
      continue;
    }
    ggml_tensor* y = nullptr;
    for (int t0 = 0; t0 < T; t0 += kRowChunk) {
      const int tc = std::min(kRowChunk, T - t0);
      ggml_tensor* cc = ggml_view_2d(c, cur, h.n_embd, tc, cur->nb[1], (size_t)t0 * cur->nb[1]);
      ggml_tensor *ids, *w;
      router(g, l, cc, &ids, &w, route_file() != nullptr);
      if (skip & 1) {
        ggml_tensor* part = ggml_add(c, ggml_scale(c, cc, 0.0f), ggml_scale(c, ggml_sum(c, w), 0.0f));
        y = y ? ggml_concat(c, y, part, 1) : part;
        continue;
      }
      if (route_file()) {
        ggml_set_output(ids);
        logged.push_back({l, ids});
      }
      ggml_tensor* part = experts(g, g_ex[l].slot, cc, ids, w);
      y = y ? ggml_concat(c, y, part, 1) : part;
    }
    x = ggml_add(c, y, ffn_inp);
  }
  if (g_mtp) g.expand(ggml_cpy(c, x, cols(c, g_hid, T)));
  ggml_tensor* last = ggml_view_2d(c, x, h.n_embd, n_logits, x->nb[1], (size_t)(T - n_logits) * x->nb[1]);
  if (skip & 16) {
    ggml_tensor* lg0 = ggml_scale(c, ggml_repeat_4d(c, ggml_sum(c, last), h.n_vocab, 1, 1, 1), 0.0f);
    ggml_set_output(lg0);
    g.expand(lg0);
    run(g);
    return read_logits(lg0);
  }
  ggml_tensor* lg = logits_of(g, last);
  for (auto& [l, ids] : logged) g.expand(ids);
  run(g);
  if (g_reserve_only) return {};
  for (size_t i = 0; i < logged.size();) {
    const int l = logged[i].first;
    std::vector<int32_t> all;
    for (; i < logged.size() && logged[i].first == l; ++i) {
      const size_t n0 = all.size();
      all.resize(n0 + ggml_nelements(logged[i].second));
      ggml_backend_tensor_get(logged[i].second, all.data() + n0, 0, ggml_nbytes(logged[i].second));
    }
    log_routes(s.p0, T, l, all.data());
  }
  std::vector<float> out((size_t)h.n_vocab * n_logits);
  ggml_backend_tensor_get(lg, out.data(), 0, out.size() * 4);
  return out;
}

// Fewer slots than experts: one graph per layer up to the router, then the experts.
static std::vector<float> forward_layers(const Step& s, const std::vector<int32_t>& toks, std::span<const InputRows> rows) {
  const Config& h = g_cfg;
  const int T = s.T;
  const bool sweep = T >= g_sweep;
  {
    G g;
    g.expand(ggml_cpy(g.c, ggml_get_rows(g.c, g_tok_embd, g.in(GGML_TYPE_I32, {T}, toks)), cols(g.c, g_x, T)));
    run(g);
  }
  for (const InputRows& r : rows)
    ggml_backend_tensor_set(g_x, r.rows, (size_t)r.first * g_x->nb[1], (size_t)r.count * h.n_embd * sizeof(float));
  int host_area = 0;
  std::vector<float> pending;  // CPU expert output still to add to the hidden state (decode)
  int first_moe = 0;
  while (!h.moe[first_moe]) ++first_moe;
  if (sweep) prefetch_start(host_area, first_moe, uncached(first_moe));
  for (int l = 0; l < h.n_layer; ++l) {
    double t0 = now_s();
    std::vector<int32_t> ids_host;
    std::vector<ggml_tensor*> id_parts;
    {
      G g;
      ggml_context* c = g.c;
      ggml_tensor* pos = g.in(GGML_TYPE_I32, {T}, s.pos);
      ggml_tensor* x = cols(c, g_x, T);
      if (!pending.empty()) {
        x = ggml_add(c, x, g.in(GGML_TYPE_F32, {h.n_embd, T}, pending));
        pending.clear();
      }
      ggml_tensor* ffn_inp = attention(g, l, s, x, pos);
      ggml_tensor* cur = norm(c, ffn_inp, g_layers[l].ffn_norm);
      if (!h.moe[l]) {
        g.expand(ggml_cpy(c, ggml_add(c, dense_ffn(g, l, cur), ffn_inp), cols(c, g_x, T)));
      } else {
        g.expand(ggml_cpy(c, ffn_inp, cols(c, g_ffn_inp, T)));
        g.expand(ggml_cpy(c, cur, cols(c, g_cur, T)));
        for (int a = 0; a < T; a += kRowChunk) {
          const int tc = std::min(kRowChunk, T - a);
          ggml_tensor *ids, *w;
          router(g, l, ggml_view_2d(c, cur, h.n_embd, tc, cur->nb[1], (size_t)a * cur->nb[1]), &ids, &w, true);
          g.expand(ggml_cpy(c, w, ggml_view_3d(c, g_w, 1, h.n_expert_used, tc, g_w->nb[1], g_w->nb[2], (size_t)a * g_w->nb[2])));
          ggml_set_output(ids);
          g.expand(ids);
          id_parts.push_back(ids);
        }
      }
      run(g);
      if (h.moe[l]) {
        ids_host.resize((size_t)h.n_expert_used * T);
        size_t off = 0;
        for (ggml_tensor* p : id_parts) {
          ggml_backend_tensor_get(p, ids_host.data() + off, 0, ggml_nbytes(p));
          off += ggml_nelements(p);
        }
      }
    }
    g_t_attn += now_s() - t0;
    if (!h.moe[l]) continue;
    log_routes(s.p0, T, l, ids_host.data());
    const double t1 = now_s();
    ExpertLayer& X = g_ex[l];
    admit_wait(l);
    int distinct = 0;
    {
      std::vector<char> seen(h.n_expert, 0);
      for (int32_t e : ids_host) distinct += !seen[e]++;
    }
    std::vector<int32_t> slot_ids;
    ggml_tensor* exps[3];
    std::vector<float> w_gpu;  // decode: weights with misses zeroed
    std::vector<std::pair<int, float>> miss;
    if (sweep || distinct > g_slots - h.n_expert_used) {
      fill_staging(l, ids_host, sweep ? host_area : -1);
      for (int p = 0; p < 3; ++p) exps[p] = X.stage[p];
      slot_ids = ids_host;
      if (sweep) {
        host_area ^= 1;
        int nl = l + 1;
        while (nl < h.n_layer && !h.moe[nl]) ++nl;
        if (nl < h.n_layer) prefetch_start(host_area, nl, uncached(nl));
      }
    } else if (T == 1) {
      const int nu = h.n_expert_used;
      w_gpu.resize(nu);
      ggml_backend_tensor_get(g_w, w_gpu.data(), 0, nu * 4);
      slot_ids.assign(nu, 0);
      for (int k = 0; k < nu; ++k) {
        const int e = ids_host[k];
        ++g_st.uses;
        if (X.slot_of[e] >= 0) {
          ++g_st.hits;
          slot_ids[k] = X.slot_of[e];
          X.score[X.slot_of[e]] = X.score[X.slot_of[e]] * 0.98 + 1.0;
        } else {
          miss.push_back({e, w_gpu[k]});
          w_gpu[k] = 0.0f;
          for (int p = 0; p < 3; ++p) {
            const FileTensor* f = X.f[p];
            const uintptr_t a = (uintptr_t)(g_maps[f->file] + f->offset + (uint64_t)e * X.eb[p]);
            const uintptr_t pg = a & ~(uintptr_t)4095;
            madvise((void*)pg, X.eb[p] + (a - pg), MADV_WILLNEED);
          }
          g_st.bytes_read += expert_bytes(X);
        }
      }
      for (int p = 0; p < 3; ++p) exps[p] = X.slot[p];
    } else {
      route_to_slots(l, ids_host, slot_ids);
      for (int p = 0; p < 3; ++p) exps[p] = X.slot[p];
    }
    G g;
    ggml_context* c = g.c;
    for (int a = 0; a < T; a += kRowChunk) {
      const int tc = std::min(kRowChunk, T - a);
      std::vector<int32_t> part(slot_ids.begin() + (size_t)a * h.n_expert_used, slot_ids.begin() + (size_t)(a + tc) * h.n_expert_used);
      ggml_tensor* ids = g.in(GGML_TYPE_I32, {h.n_expert_used, tc}, part);
      ggml_tensor* w = w_gpu.empty() ? ggml_view_3d(c, g_w, 1, h.n_expert_used, tc, g_w->nb[1], g_w->nb[2], (size_t)a * g_w->nb[2])
                                     : g.in(GGML_TYPE_F32, {1, h.n_expert_used, tc}, w_gpu);
      ggml_tensor* y = experts(g, exps, cols(c, g_cur, tc, a), ids, w);
      g.expand(ggml_cpy(c, ggml_add(c, y, cols(c, g_ffn_inp, tc, a)), cols(c, g_x, tc, a)));
    }
    run_async(g);
    if (!miss.empty()) {
      const double tc0 = now_s();
      std::vector<float> cur_h(h.n_embd);
      ggml_backend_tensor_get(g_cur, cur_h.data(), 0, cur_h.size() * 4);
      G cg(1024);
      ggml_tensor* xh = cg.in(GGML_TYPE_F32, {h.n_embd, 1}, cur_h);
      ggml_tensor* acc = nullptr;
      for (auto [e, w] : miss) {
        auto v = [&](int p) {
          ggml_tensor* t = g_cpu_ex[l][p];
          return ggml_view_2d(cg.c, t, t->ne[0], t->ne[1], t->nb[1], (size_t)e * t->nb[2]);
        };
        ggml_tensor* gt = ggml_mul_mat(cg.c, v(0), xh);
        ggml_tensor* ut = ggml_mul_mat(cg.c, v(1), xh);
        ggml_tensor* y = ggml_scale(cg.c, ggml_mul_mat(cg.c, v(2), ggml_swiglu_split(cg.c, gt, ut)), w);
        acc = acc ? ggml_add(cg.c, acc, y) : y;
      }
      ggml_set_output(acc);
      cg.expand(acc);
      run_cpu(cg);
      pending.resize(h.n_embd);
      ggml_backend_tensor_get(acc, pending.data(), 0, pending.size() * 4);
      g_t_cpu += now_s() - tc0;
    }
    ggml_backend_synchronize(g_be);
    if (!miss.empty() && g_adm_per_layer > 0) {
      std::vector<char> used(g_slots, 0);
      for (int k = 0; k < h.n_expert_used; ++k)
        if (X.slot_of[ids_host[k]] >= 0) used[X.slot_of[ids_host[k]]] = 1;
      int admitted = 0;
      for (auto [e, w] : miss) {
        if (admitted >= g_adm_per_layer) break;
        int victim = -1;
        double best = 1e300;
        for (int sl = 0; sl < g_slots; ++sl) {
          if (used[sl]) continue;
          const double sc = X.expert_of[sl] < 0 ? -1.0 : X.score[sl];
          if (sc < best) { best = sc; victim = sl; }
        }
        if (victim < 0) break;
        if (X.expert_of[victim] >= 0) X.slot_of[X.expert_of[victim]] = -1;
        X.expert_of[victim] = e;
        X.slot_of[e] = victim;
        X.score[victim] = 1.0;
        used[victim] = 1;
        {
          std::lock_guard<std::mutex> lk(g_adm_mu);
          g_adm_queue.push_back({l, e, victim});
          ++g_adm_pending[l];
        }
        g_adm_cv.notify_all();
        ++admitted;
      }
    }
    g_t_moe += now_s() - t1;
  }
  if (g_pref.joinable()) g_pref.join();
  G g;
  ggml_tensor* last = ggml_view_2d(g.c, g_x, h.n_embd, 1, g_x->nb[1], (size_t)(T - 1) * g_x->nb[1]);
  if (!pending.empty()) last = ggml_add(g.c, last, g.in(GGML_TYPE_F32, {h.n_embd, 1}, pending));
  ggml_tensor* lg = logits_of(g, last);
  run(g);
  return read_logits(lg);
}

// ---------------------------------------------------------------------------------------------
// API

struct Session {
  ggml_context* ctx = nullptr;
  ggml_backend_buffer_t buf = nullptr;
  std::vector<ggml_tensor*> kc, vc;  // per layer, then the NextN layer's ring when MTP is on
  ggml_tensor* hprev = nullptr;      // hidden row of the last position SaveHidden kept (MTP)
};

static bool g_loaded = false;
static Info g_info;

// The compute buffer only grows (ggml-alloc keeps it at the largest graph so far). Allocate its peak at load: a
// full prefill pass that ends at the context end, so the most key rows. Gufo checks --sessions against the free
// memory after load (ResourceClaim), which then already excludes it. With every expert resident the pass is one
// graph, reserved without computing; otherwise it runs, into a session that is dropped.
static void reserve_compute() {
  const int T = std::min(g_tmax, g_ctx);
  Session* s = CreateSession();
  const std::vector<std::int32_t> toks(T, 0);
  g_reserve_only = g_all;
  try {
    (void)Forward(s, toks, g_ctx - T);
  } catch (...) {
    g_reserve_only = false;
    DestroySession(s);
    throw;
  }
  g_reserve_only = false;
  DestroySession(s);
}

static size_t layer_rows(int l) { return g_cfg.swa[l] ? (size_t)ring_rows() : (size_t)g_ctx_pad; }

static bool g_load_failed = false;

static void load(const Options& o);

void Load(const Options& o) {
  if (g_loaded) die("the engine is already loaded in this process");
  ggml_set_abort_callback(abort_message);
  // a failed load leaves globals half set (files, weights, threads): no second try in this process
  if (g_load_failed) die("an earlier load failed in this process; start a new one");
  try {
    load(o);
  } catch (...) {
    g_load_failed = true;
    g_loaded = false;  // reserve_compute runs after the engine counts as loaded
    Shutdown();
    throw;
  }
}

static void load(const Options& o) {
  if (o.context < 256 || o.ubatch < 1) die("invalid context or ubatch");
  g_ctx = o.context;
  g_ctx_pad = pad_to(o.context, 256);
  g_tmax = o.ubatch;
  g_adm_per_layer = std::max(0, o.admit_per_layer);
  g_be = ggml_backend_cuda_init(0);
  if (!g_be) die("no HIP device");
  const double t = now_s();
  open_model(o.model_path, o.mtp ? o.mtp_path : std::string());
  // the slots first: MTP drafts only on the one-graph path, every expert resident, which a cache at or above
  // the experts' size gives too
  init_experts(o.expert_cache_gib);
  g_mtp = o.mtp && g_cfg.mtp && g_all;
  if (o.mtp && !g_mtp)
    fprintf(stderr, "mimo-v26: MTP drafting off: %s\n",
            !g_cfg.mtp ? "the model file has no complete NextN layer"
                       : "it needs every routed expert in GPU memory (--expert-cache-gib 0, or at least the experts' size)");
  load_weights();
  init_acts();
  if (!g_all) {
    init_cpu_experts(o.cpu_threads);
    admit_init();
  }
  g_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_be));
  const Config& h = g_cfg;
  g_info.layers = h.n_layer;
  g_info.vocab = h.n_vocab;
  g_info.n_embd = h.n_embd;
  g_info.eos = h.eos;
  g_info.context = g_ctx;
  g_info.ubatch = g_tmax;
  g_info.slots = g_slots;
  g_info.all_experts_resident = g_all;
  g_info.mtp = g_mtp;
  g_info.resident_bytes = g_resident_bytes;
  g_info.expert_cache_bytes = ggml_backend_buffer_get_size(g_slot_buf);
  g_info.staging_bytes = g_staging_bytes;
  size_t sb = 0;
  for (int l = 0; l < h.n_layer + (g_mtp ? 1 : 0); ++l)
    sb += layer_rows(l) * (size_t)h.n_head_kv[l] * (h.head_k + h.head_v) * sizeof(ggml_fp16_t);
  g_info.session_bytes = sb;
  g_loaded = true;
  reserve_compute();
  g_info.compute_bytes = ggml_gallocr_get_buffer_size(g_alloc, 0);
  fprintf(stderr, "mimo-v26: loaded in %.1f s (%d slots per layer, session %.2f GiB, compute buffer %.2f GiB)\n",
          now_s() - t, g_slots, sb / 1073741824.0, g_info.compute_bytes / 1073741824.0);
}

const Info& GetInfo() { return g_info; }
bool Loaded() { return g_loaded; }

void Shutdown() {
  if (g_adm_thread.joinable()) {
    {
      std::lock_guard<std::mutex> lk(g_adm_mu);
      g_adm_stop = true;
    }
    g_adm_cv.notify_all();
    g_adm_thread.join();
  }
  if (g_pref.joinable()) g_pref.join();
  // unregister while the HIP runtime is alive, not in static destruction
  (void)hipDeviceSynchronize();
  pinned_reset();
}

Session* CreateSession() {
  if (!g_loaded) die("the engine is not loaded");
  const Config& h = g_cfg;
  auto s = std::make_unique<Session>();
  s->ctx = ggml_init({ggml_tensor_overhead() * (size_t)(2 * h.n_layer + 12), nullptr, true});
  for (int l = 0; l < h.n_layer + (g_mtp ? 1 : 0); ++l) {
    s->kc.push_back(ggml_new_tensor_3d(s->ctx, GGML_TYPE_F16, h.head_k, h.n_head_kv[l], (int64_t)layer_rows(l)));
    s->vc.push_back(ggml_new_tensor_3d(s->ctx, GGML_TYPE_F16, h.head_v, h.n_head_kv[l], (int64_t)layer_rows(l)));
  }
  s->hprev = ggml_new_tensor_1d(s->ctx, GGML_TYPE_F32, h.n_embd);
  s->buf = ggml_backend_alloc_ctx_tensors(s->ctx, g_be);
  if (!s->buf) {
    ggml_free(s->ctx);
    die("cannot allocate a session's key and value rows");
  }
  // finite zeros everywhere: rows not written yet are masked, but must not be NaN
  ggml_backend_buffer_clear(s->buf, 0);
  return s.release();
}

void DestroySession(Session* s) {
  if (!s) return;
  if (s->buf) ggml_backend_buffer_free(s->buf);
  if (s->ctx) ggml_free(s->ctx);
  delete s;
}

void* Rows(Session* s, int layer, int part, std::size_t* bytes) {
  if (!s || layer < 0 || layer >= g_cfg.n_layer || part < 0 || part > 1) die("invalid row request");
  ggml_tensor* t = part == 0 ? s->kc[layer] : s->vc[layer];
  if (bytes) *bytes = ggml_nbytes(t);
  return t->data;
}

bool LayerIsSliding(int layer) { return g_cfg.swa.at(layer); }
int RingRows() { return ring_rows(); }
std::size_t RowBytes(int layer, int part) {
  return (size_t)g_cfg.n_head_kv.at(layer) * (part == 0 ? g_cfg.head_k : g_cfg.head_v) * sizeof(ggml_fp16_t);
}

::ggml_backend* Backend() {
  if (!g_loaded) die("the engine is not loaded");
  return g_be;
}

std::vector<float> Forward(Session* s, std::span<const std::int32_t> tokens, int p0, std::span<const InputRows> rows,
                           int n_logits) {
  if (!g_loaded || !s) die("the engine is not loaded");
  if (tokens.empty() || (int)tokens.size() > g_tmax || p0 < 0 || p0 + (int)tokens.size() > g_ctx)
    die("forward outside the session's context or the prefill batch");
  if (n_logits < 1 || n_logits > (int)tokens.size() || (n_logits > 1 && !g_all))
    die("invalid number of logit rows");
  for (const std::int32_t t : tokens)
    if (t < 0 || t >= g_cfg.n_vocab) die("token id out of range");
  for (const InputRows& r : rows)
    if (r.first < 0 || r.count <= 0 || r.first + r.count > (int)tokens.size() || !r.rows) die("input rows outside the batch");
  for (int l = 0; l < g_cfg.n_layer; ++l) {
    g_layers[l].kc = s->kc[l];
    g_layers[l].vc = s->vc[l];
  }
  Step st;
  st.p0 = p0;
  st.T = (int)tokens.size();
  for (int t = 0; t < st.T; ++t) st.pos.push_back(p0 + t);
  plan_swa(st);
  const std::vector<int32_t> toks(tokens.begin(), tokens.end());
  // MIMO_STATS: every 50 single-token calls, where decode time went. Standalone only, like
  // MIMO_PROF_SKIP: the module must not change its output because of an inherited variable.
#ifdef MIMO_STANDALONE
  static const bool stats = getenv("MIMO_STATS") != nullptr;
#else
  static constexpr bool stats = false;
#endif
  if (!stats || st.T != 1) return g_all ? forward_resident(st, toks, rows, n_logits) : forward_layers(st, toks, rows);
  static int n = 0;
  static double wall = 0, a0, m0, c0;
  static uint64_t uses0, hits0;
  if (n == 0) {
    wall = 0;
    a0 = g_t_attn; m0 = g_t_moe; c0 = g_t_cpu;
    uses0 = g_st.uses; hits0 = g_st.hits;
  }
  const double t0 = now_s();
  auto out = g_all ? forward_resident(st, toks, rows, n_logits) : forward_layers(st, toks, rows);
  wall += now_s() - t0;
  if (++n == 50) {
    fprintf(stderr, "mimo-v26: decode 50 tokens: %.2f s, attention+router %.2f, experts %.2f (CPU %.2f), admission wait %.2f, hits %.1f%%\n",
            wall, g_t_attn - a0, g_t_moe - m0, g_t_cpu - c0, g_t_admit,
            100.0 * (g_st.hits - hits0) / std::max<uint64_t>(1, g_st.uses - uses0));
    n = 0;
  }
  return out;
}

bool HasMtp() { return g_mtp; }

void SaveHidden(Session* s, int col) {
  if (!g_mtp || !s || col < 0 || col >= g_tmax) die("invalid hidden row");
  HIP_OK(hipMemcpy(s->hprev->data, (char*)g_hid->data + (size_t)col * g_hid->nb[1], ggml_nbytes(s->hprev),
                   hipMemcpyDeviceToDevice));
}

int MtpDraft(Session* s, int p0, std::span<const std::int32_t> tokens, std::span<const int> cols) {
  const Config& h = g_cfg;
  if (!g_mtp || !s) die("MTP is not loaded");
  const int n = (int)tokens.size();
  if (n < 1 || n != (int)cols.size() || n > g_tmax || p0 < 0 || p0 + n > g_ctx) die("invalid MTP draft rows");
  for (int i = 0; i < n; ++i)
    if (tokens[i] < 0 || tokens[i] >= h.n_vocab || cols[i] < (i == 0 ? -1 : 0) || cols[i] >= g_tmax)
      die("invalid MTP draft input");
  const int L = h.n_layer;
  g_layers[L].kc = s->kc[L];
  g_layers[L].vc = s->vc[L];
  Step st;
  st.p0 = p0;
  st.T = n;
  for (int t = 0; t < n; ++t) st.pos.push_back(p0 + t);
  plan_swa(st);
  G g(4096);
  ggml_context* c = g.c;
  // hidden inputs: row i is the trunk's last-layer state of position p0 + i - 1
  ggml_tensor* hin = nullptr;
  std::vector<int32_t> idx;
  for (int i = cols[0] < 0 ? 1 : 0; i < n; ++i) idx.push_back(cols[i]);
  if (!idx.empty()) hin = ggml_get_rows(c, g_hid, g.in(GGML_TYPE_I32, {(int64_t)idx.size()}, idx));
  if (cols[0] < 0) {
    ggml_tensor* first = ggml_reshape_2d(c, s->hprev, h.n_embd, 1);
    hin = hin ? ggml_concat(c, first, hin, 1) : first;
  }
  std::vector<int32_t> tk(tokens.begin(), tokens.end());
  ggml_tensor* e = ggml_get_rows(c, g_tok_embd, g.in(GGML_TYPE_I32, {n}, tk));
  ggml_tensor* cat = ggml_concat(c, norm(c, e, g_mtp_enorm), norm(c, hin, g_mtp_hnorm), 0);
  ggml_tensor* cur = ggml_mul_mat(c, g_mtp_eh, cat);
  ggml_tensor* pos = g.in(GGML_TYPE_I32, {n}, st.pos);
  ggml_tensor* ffn_inp = attention(g, L, st, cur, pos);
  ggml_tensor* y = ggml_add(c, dense_ffn(g, L, norm(c, ffn_inp, g_layers[L].ffn_norm)), ffn_inp);
  ggml_tensor* last = ggml_view_2d(c, y, h.n_embd, 1, y->nb[1], (size_t)(n - 1) * y->nb[1]);
  ggml_tensor* am = ggml_argmax(c, ggml_mul_mat(c, g_output, norm(c, last, g_mtp_head_norm)));
  ggml_set_output(am);
  g.expand(am);
  run(g);
  int32_t d = 0;
  ggml_backend_tensor_get(am, &d, 0, sizeof d);
  return d;
}

}  // namespace gufo::models::mimo_v26::engine
