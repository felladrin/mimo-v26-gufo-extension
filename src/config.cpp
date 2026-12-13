#include "config.hpp"

#include <algorithm>
#include <limits>

namespace gufo::models::mimo_v26 {

std::optional<Config> ReadConfig(const MetadataSource& m, std::string* error) {
  std::string missing;
  const auto fail = [&](std::string message) -> std::optional<Config> {
    if (error)
      *error = std::move(message);
    return std::nullopt;
  };
  if (m.string("general.architecture").value_or("") != "mimo2")
    return fail("architecture is not mimo2");
  const std::string p = "mimo2.";
  const auto u32 = [&](const char* key, int& out) {
    const auto v = m.u32(p + key);
    if (!v || *v == 0 || *v > 1u << 30)
      missing += missing.empty() ? key : std::string(", ") + key;
    else
      out = static_cast<int>(*v);
  };
  const auto f32 = [&](const char* key, float& out) {
    const auto v = m.f32(p + key);
    if (!v || !(*v > 0))
      missing += missing.empty() ? key : std::string(", ") + key;
    else
      out = *v;
  };
  Config c;
  int n_all = 0;
  u32("block_count", n_all);
  u32("embedding_length", c.n_embd);
  u32("attention.head_count", c.n_head);
  u32("attention.key_length", c.head_k);
  u32("attention.value_length", c.head_v);
  u32("rope.dimension_count", c.n_rot);
  u32("feed_forward_length", c.n_ff);
  u32("expert_feed_forward_length", c.n_ff_exp);
  u32("expert_count", c.n_expert);
  u32("expert_used_count", c.n_expert_used);
  u32("context_length", c.n_ctx_train);
  u32("attention.sliding_window", c.n_swa);
  f32("attention.layer_norm_rms_epsilon", c.rms_eps);
  f32("rope.freq_base", c.rope_base);
  f32("rope.freq_base_swa", c.rope_base_swa);
  if (!missing.empty())
    return fail("missing or invalid mimo2 metadata: " + missing);
  const std::uint32_t n_nextn = m.u32(p + "nextn_predict_layers").value_or(0);
  if (n_nextn >= static_cast<std::uint32_t>(n_all))
    return fail("nextn_predict_layers must be below block_count");
  c.n_nextn = static_cast<int>(n_nextn);
  c.n_layer = n_all - c.n_nextn;
  if (const auto vs = m.f32(p + "attention.value_scale"); vs && *vs > 0)
    c.v_scale = *vs;
  if (m.u32(p + "expert_gating_func").value_or(0) != 2)
    return fail("expert gating is not sigmoid (expert_gating_func 2)");
  if (m.u32(p + "expert_group_count").value_or(1) > 1)
    return fail("grouped expert routing is not supported");
  const auto kv = m.ints(p + "attention.head_count_kv");
  const auto pat = m.ints(p + "attention.sliding_window_pattern");
  if (kv.size() != static_cast<std::size_t>(n_all) ||
      pat.size() != static_cast<std::size_t>(n_all))
    return fail("head_count_kv and sliding_window_pattern need one value per layer");
  // products of metadata values in 64 bits: each factor may be up to 2^30
  const auto qkv_rows = [&](std::int64_t kvh) {
    return static_cast<std::uint64_t>(c.n_head) * static_cast<std::uint64_t>(c.head_k) +
           static_cast<std::uint64_t>(kvh) * (static_cast<std::uint64_t>(c.head_k) + static_cast<std::uint64_t>(c.head_v));
  };
  if (c.n_layer < 2 || c.n_head % 2 || c.n_rot > c.head_k ||
      c.n_expert_used > c.n_expert)
    return fail("inconsistent mimo2 dimensions");
  for (int l = 0; l < c.n_layer; ++l) {
    if (kv[l] <= 0 || c.n_head % kv[l] != 0)
      return fail("layer " + std::to_string(l) + ": invalid KV head count");
    c.n_head_kv.push_back(static_cast<int>(kv[l]));
    c.swa.push_back(pat[l] != 0);
    const std::string b = "blk." + std::to_string(l) + ".";
    const auto qkv = m.tensor(b + "attn_qkv.weight");
    if (qkv.size() < 2 || qkv[0] != static_cast<std::uint64_t>(c.n_embd) ||
        qkv[1] != qkv_rows(kv[l]))
      return fail("layer " + std::to_string(l) +
                  ": missing or mismatched fused attn_qkv");
    if (c.swa.back() != !m.tensor(b + "attn_sinks.weight").empty())
      return fail("layer " + std::to_string(l) +
                  ": attention sinks must be present exactly on sliding-window layers");
    const bool moe = !m.tensor(b + "ffn_gate_inp.weight").empty();
    if (moe ? m.tensor(b + "ffn_gate_exps.weight").empty() ||
                  m.tensor(b + "exp_probs_b.bias").empty()
            : m.tensor(b + "ffn_up.weight").empty())
      return fail("layer " + std::to_string(l) + ": incomplete feed-forward tensors");
    c.moe.push_back(moe);
  }
  if (c.n_nextn > 0) {
    const std::string b = "blk." + std::to_string(c.n_layer) + ".";
    const auto proj = m.tensor(b + "nextn.eh_proj.weight");
    const auto qkv = m.tensor(b + "attn_qkv.weight");
    const auto kvh = kv[c.n_layer];
    if (proj.size() >= 2 && proj[0] == 2 * static_cast<std::uint64_t>(c.n_embd) && kvh > 0 &&
        c.n_head % kvh == 0 && qkv.size() >= 2 &&
        qkv[1] == qkv_rows(kvh) &&
        !m.tensor(b + "ffn_up.weight").empty() && !m.tensor(b + "nextn.enorm.weight").empty() &&
        !m.tensor(b + "nextn.hnorm.weight").empty() &&
        (pat[c.n_layer] == 0 || !m.tensor(b + "attn_sinks.weight").empty())) {
      c.mtp = true;
      c.mtp_head_kv = static_cast<int>(kvh);
      c.mtp_swa = pat[c.n_layer] != 0;
    }
  }
  if (std::find(c.moe.begin(), c.moe.end(), true) == c.moe.end())
    return fail("no layer has routed experts");
  const auto embd = m.tensor("token_embd.weight");
  if (embd.size() < 2 || embd[0] != static_cast<std::uint64_t>(c.n_embd) ||
      embd[1] == 0 || embd[1] > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
      m.tensor("output.weight").empty())
    return fail("missing or mismatched token embeddings or output");
  c.n_vocab = static_cast<int>(embd[1]);
  const auto eos = m.u32("tokenizer.ggml.eos_token_id");
  if (!eos || !ValidEos(*eos, static_cast<std::uint64_t>(c.n_vocab)))
    return fail("missing or invalid EOS token");
  c.eos = static_cast<int>(*eos);
  return c;
}

std::string CheckNextnSidecar(const Config& model, const TensorShapes& model_nextn,
                              const TensorShapes& sidecar_nextn) {
  const std::string layer = "blk." + std::to_string(model.n_layer);
  if (!model.mtp)
    return "the model file has no complete NextN layer (" + layer +
           ", mimo2.nextn_predict_layers above 0), so there is nothing for --mtp-gguf to replace";
  const auto shape = [](const std::vector<std::uint64_t>& d) {
    std::string s = "[";
    for (std::size_t i = 0; i < d.size(); ++i)
      s += (i ? ", " : "") + std::to_string(d[i]);
    return s + "]";
  };
  for (const auto& [name, dims] : model_nextn) {
    const auto it = sidecar_nextn.find(name);
    if (it == sidecar_nextn.end())
      return "it has no " + name;
    if (it->second != dims)
      return name + " is " + shape(it->second) + " there, " + shape(dims) + " in the model file";
  }
  for (const auto& [name, dims] : sidecar_nextn)
    if (!model_nextn.count(name))
      return "it has " + name + ", which the model file's NextN layer has not";
  return "";
}

}  // namespace gufo::models::mimo_v26
