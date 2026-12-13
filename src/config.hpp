#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::mimo_v26 {

// The probe and the tokenizer accept the same end-of-sequence ids: inside the
// vocabulary and not 0, which a converter writes when it has none.
constexpr bool ValidEos(std::uint64_t id, std::uint64_t vocab_size) {
  return id > 0 && id < vocab_size;
}

// GGUF metadata and tensor lookups, so the probe (Gufo's GGUF reader), the
// engine (ggml's) and CPU tests read the configuration the same way.
struct MetadataSource {
  std::function<std::optional<std::string>(std::string_view)> string;
  std::function<std::optional<std::uint32_t>(std::string_view)> u32;
  std::function<std::optional<float>(std::string_view)> f32;
  // Integer array (INT32 or UINT32 elements); empty when missing.
  std::function<std::vector<std::int64_t>(std::string_view)> ints;
  // Dimensions of a tensor; empty when missing.
  std::function<std::vector<std::uint64_t>(std::string_view)> tensor;
};

// MiMo-V2.6-Flash's text configuration as the engine needs it (llama.cpp
// src/models/mimo2.cpp). `n_layer` counts the trunk layers; the NextN (MTP)
// layers that follow them in the GGUF are not part of the trunk.
struct Config {
  int n_layer = 0, n_nextn = 0, n_embd = 0, n_head = 0, head_k = 0, head_v = 0,
      n_rot = 0;
  int n_ff = 0, n_ff_exp = 0, n_expert = 0, n_expert_used = 0;
  int n_vocab = 0, n_ctx_train = 0, n_swa = 0;
  float rms_eps = 0, rope_base = 0, rope_base_swa = 0, v_scale = 1;
  int eos = 0;
  std::vector<int> n_head_kv;  // per trunk layer
  std::vector<bool> swa;       // per trunk layer: sliding-window attention
  std::vector<bool> moe;       // per trunk layer: routed experts (else dense FFN)
  // The first NextN (MTP) layer, blk.<n_layer>, when the file has one with its
  // projection: KV heads and whether it uses the sliding window.
  bool mtp = false;
  int mtp_head_kv = 0;
  bool mtp_swa = false;
};

// Reads and checks the configuration: architecture `mimo2`, sigmoid routing
// with one expert group, per-layer KV heads and sliding-window pattern, sinks
// on every sliding-window layer. Returns nullopt with `error` set otherwise.
std::optional<Config> ReadConfig(const MetadataSource& source,
                                 std::string* error);

// Tensor shapes by name.
using TensorShapes = std::map<std::string, std::vector<std::uint64_t>>;

// --mtp-gguf: a NextN layer from another GGUF replaces the model file's
// blk.<n_layer>.* tensors, so it must be that layer: the same tensor names and
// shapes (the types may differ). `model_nextn` and `sidecar_nextn` hold the
// blk.<n_layer>.* tensors of each file. Returns the reason it is not, or "".
std::string CheckNextnSidecar(const Config& model, const TensorShapes& model_nextn,
                              const TensorShapes& sidecar_nextn);

}  // namespace gufo::models::mimo_v26
