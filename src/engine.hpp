#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

struct ggml_backend;

// The MiMo-V2.6-Flash engine: ggml (HIP) graphs and an own expert store. With
// every routed expert in device slots the whole forward pass is one graph;
// with fewer slots, decode computes the missed experts on the CPU straight
// from the mapped GGUF while the GPU computes the cached ones, and prefill
// stages each layer's experts. One engine per process; callers serialize
// every call.
namespace gufo::models::mimo_v26::engine {

struct Options {
  std::string model_path;   // first shard
  int context{65536};       // positions per session
  int ubatch{2048};         // most tokens per Forward (above 2048 the load fails; see the README's Limits)
  double expert_cache_gib{0};  // device slots for routed experts; 0 or more than the experts: all of them
  int admit_per_layer{4};   // decode misses admitted to the device slots per layer
  int cpu_threads{0};       // CPU expert threads (0: half the hardware threads)
  bool mtp{true};           // load the first NextN layer for one-token drafts (every expert resident only)
  // A GGUF holding that NextN layer (llama.cpp's mtp-*.gguf sidecar). Measured 2026-12-13 on AesSedai's
  // BPW2.5 file: its own Q6_K copy accepted 47 % of drafts, the Q8_0 sidecar's 69 % (driver, short prompt).
  std::string mtp_path;
};

struct Info {
  int layers{0};
  int n_embd{0};
  int vocab{0};
  int eos{0};
  int context{0};
  int ubatch{0};
  int slots{0};                       // device expert slots per MoE layer
  bool all_experts_resident{false};   // slots == experts: one graph per forward
  bool mtp{false};                    // MtpDraft available
  std::size_t resident_bytes{0};      // weights and activations
  std::size_t expert_cache_bytes{0};  // device slots
  std::size_t staging_bytes{0};       // device staging + pinned host areas
  std::size_t session_bytes{0};       // one session's key and value rows
  std::size_t compute_bytes{0};       // the graph compute buffer, allocated at load at its peak
};

// Per-session state: the key and value rows of every layer. Full-attention
// layers keep every position; sliding-window layers keep a ring of RingRows()
// positions (the window plus room; position p in row p % RingRows()).
struct Session;

// Loads the model; throws std::runtime_error. A second call throws.
void Load(const Options& options);
[[nodiscard]] const Info& GetInfo();
[[nodiscard]] bool Loaded();
// Stops the engine's worker threads (process teardown).
void Shutdown();

[[nodiscard]] Session* CreateSession();
void DestroySession(Session* session);

// Device memory of one layer's rows: part 0 keys, 1 values; `bytes` gets the
// size of the whole tensor. Full-attention layers: row p is position p;
// sliding-window layers: a ring of `RingRows()` rows.
[[nodiscard]] void* Rows(Session* session, int layer, int part, std::size_t* bytes);
[[nodiscard]] bool LayerIsSliding(int layer);
[[nodiscard]] int RingRows();
// Bytes of one position of a full-attention layer's keys (part 0) or values (part 1).
[[nodiscard]] std::size_t RowBytes(int layer, int part);

// Input rows that replace the token embeddings of `count` consecutive tokens
// of a Forward call, starting at index `first` of its tokens: `count` rows of
// the model width, F32 (image embeddings).
struct InputRows {
  int first{0};
  int count{0};
  const float* rows{nullptr};
};

// Evaluates `tokens` at positions p0.. in `session` and returns the logits of
// the last `n_logits` tokens (vocab floats each, in order; more than one only
// with every expert resident). Positions before p0 must hold earlier rows.
// With MTP loaded, the tokens' last-layer hidden rows stay on the device until
// the next Forward (columns 0..T-1 for SaveHidden and MtpDraft).
std::vector<float> Forward(Session* session, std::span<const std::int32_t> tokens,
                           int p0, std::span<const InputRows> rows = {}, int n_logits = 1);

// MTP (one NextN layer, llama.cpp's graph_mtp). Row i of a draft call is
// position p0 + i: it combines token i with the trunk's hidden row of position
// p0 + i - 1, taken from column cols[i] of the latest Forward, or (cols[0] == -1)
// from the row SaveHidden kept in the session. Writes the NextN layer's keys and
// values for those positions and returns the greedy draft after the last row.
[[nodiscard]] bool HasMtp();
void SaveHidden(Session* session, int col);
[[nodiscard]] int MtpDraft(Session* session, int p0, std::span<const std::int32_t> tokens,
                           std::span<const int> cols);

// The engine's GPU backend (a ggml_backend_t), for the vision encoder; callers
// serialize its use with Forward.
[[nodiscard]] ::ggml_backend* Backend();

}  // namespace gufo::models::mimo_v26::engine
