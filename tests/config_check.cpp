// CPU check of ReadConfig on a real GGUF: the configuration it reads equals the original config.json
// (tests/data/hf-config-expected.txt, written by make_config_expected.py), and it refuses files the engine
// can't run. Reads metadata and tensor shapes only, no weights.
// With --sidecar, also CheckNextnSidecar on that NextN GGUF (llama.cpp's mtp-*.gguf).
// Usage: config_check EXPECTED_TXT [--sidecar MTP_GGUF] SHARD [SHARD...]
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string>

#include "config.hpp"
#include "gguf_metadata.hpp"
#include "ggml.h"

using namespace gufo::models::mimo_v26;

static std::string Print(const Config& c) {
  std::ostringstream o;
  char f[64];
  const auto g = [&](float v) { std::snprintf(f, sizeof f, "%g", v); return std::string(f); };
  std::string swa, kv, moe;
  for (int l = 0; l < c.n_layer; ++l) {
    swa += c.swa[l] ? '1' : '0';
    moe += c.moe[l] ? '1' : '0';
    kv += (l ? "," : "") + std::to_string(c.n_head_kv[l]);
  }
  o << "n_layer " << c.n_layer << "\nn_nextn " << c.n_nextn << "\nn_embd " << c.n_embd << "\nn_head "
    << c.n_head << "\nhead_k " << c.head_k << "\nhead_v " << c.head_v << "\nn_rot " << c.n_rot
    << "\nn_ff " << c.n_ff << "\nn_ff_exp " << c.n_ff_exp << "\nn_expert " << c.n_expert
    << "\nn_expert_used " << c.n_expert_used << "\nn_vocab " << c.n_vocab << "\nn_swa " << c.n_swa
    << "\nrms_eps " << g(c.rms_eps) << "\nrope_base " << g(c.rope_base) << "\nrope_base_swa "
    << g(c.rope_base_swa) << "\nv_scale " << g(c.v_scale) << "\neos " << c.eos << "\nswa " << swa
    << "\nn_head_kv " << kv << "\nmoe " << moe << "\nmtp " << (c.mtp ? 1 : 0) << "\n";
  return o.str();
}

int main(int argc, char** argv) {
  int a0 = 2;
  const char* sidecar = nullptr;
  if (argc > 3 && std::string(argv[2]) == "--sidecar") {
    sidecar = argv[3];
    a0 = 4;
  }
  if (argc <= a0) {
    std::fprintf(stderr, "usage: config_check EXPECTED_TXT [--sidecar MTP_GGUF] SHARD [SHARD...]\n");
    return 2;
  }
  const auto read_shapes = [](const char* path, TensorShapes& out, gguf_context** keep) {
    ggml_context* meta = nullptr;
    gguf_context* g = gguf_init_from_file(path, {true, &meta});
    if (!g) return false;
    for (int64_t t = 0; t < gguf_get_n_tensors(g); ++t) {
      const ggml_tensor* x = ggml_get_tensor(meta, gguf_get_tensor_name(g, t));
      out[x->name] = {(std::uint64_t)x->ne[0], (std::uint64_t)x->ne[1], (std::uint64_t)x->ne[2],
                      (std::uint64_t)x->ne[3]};
    }
    ggml_free(meta);
    if (keep) *keep = g; else gguf_free(g);
    return true;
  };
  TensorShapes shapes;
  gguf_context* first = nullptr;
  for (int i = a0; i < argc; ++i) {
    if (!read_shapes(argv[i], shapes, i == a0 ? &first : nullptr)) {
      std::fprintf(stderr, "FAIL: cannot read %s\n", argv[i]);
      return 1;
    }
  }
  // `hide` drops tensors, `add` adds them, `u32`/`str` override metadata: each refusal case changes one thing.
  std::set<std::string> hide;
  std::map<std::string, std::vector<std::uint64_t>> add;
  std::map<std::string, std::uint32_t> u32;
  std::map<std::string, std::string> str;
  const MetadataSource real = GgmlMetadata(first, [&](std::string_view n) {
    if (const auto a = add.find(std::string(n)); a != add.end()) return a->second;
    const auto it = shapes.find(std::string(n));
    return it == shapes.end() || hide.count(it->first) ? std::vector<std::uint64_t>{} : it->second;
  });
  MetadataSource m = real;
  m.u32 = [&](std::string_view k) -> std::optional<std::uint32_t> {
    if (const auto it = u32.find(std::string(k)); it != u32.end()) return it->second;
    return real.u32(k);
  };
  m.string = [&](std::string_view k) -> std::optional<std::string> {
    if (const auto it = str.find(std::string(k)); it != str.end()) return it->second;
    return real.string(k);
  };

  int fail = 0;
  std::string error;
  const auto cfg = ReadConfig(m, &error);
  if (!cfg) {
    std::printf("FAIL: ReadConfig refused the model: %s\n", error.c_str());
    return 1;
  }
  std::ifstream in(argv[1]);
  const std::string want((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const std::string got = Print(*cfg);
  if (want.empty() || got != want) {
    std::printf("FAIL: configuration differs from %s\n--- got\n%s--- want\n%s", argv[1], got.c_str(),
                want.c_str());
    fail = 1;
  } else {
    std::printf("PASS: configuration equals config.json (%d trunk layers, %d NextN)\n", cfg->n_layer,
                cfg->n_nextn);
  }

  // Each case must be refused for its own reason: `expect` is part of the error message.
  struct Case {
    const char* what;
    const char* expect;
    std::function<void()> change;
  };
  const Case cases[] = {
      {"another architecture", "architecture", [&] { str["general.architecture"] = "mimo3"; }},
      {"softmax routing", "sigmoid", [&] { u32["mimo2.expert_gating_func"] = 1; }},
      {"grouped routing", "grouped", [&] { u32["mimo2.expert_group_count"] = 8; }},
      {"sinks missing on a sliding-window layer", "sinks", [&] { hide.insert("blk.1.attn_sinks.weight"); }},
      {"sinks on a full-attention layer", "sinks", [&] { add["blk.5.attn_sinks.weight"] = {64, 1, 1, 1}; }},
      {"experts missing on a routed layer", "feed-forward", [&] { hide.insert("blk.7.ffn_gate_exps.weight"); }},
      {"no output", "output", [&] { hide.insert("output.weight"); }},
      {"EOS outside the vocabulary", "EOS", [&] { u32["tokenizer.ggml.eos_token_id"] = 1u << 20; }},
      // malformed files: values that used to index past the per-layer arrays, overflow, or wrap negative
      {"nextn_predict_layers of 2^32 - 1", "nextn_predict_layers",
       [&] { u32["mimo2.nextn_predict_layers"] = 0xFFFFFFFFu; }},
      {"as many NextN layers as blocks", "nextn_predict_layers", [&] { u32["mimo2.nextn_predict_layers"] = 51; }},
      {"head sizes whose product overflows 32 bits", "attn_qkv",
       [&] { u32["mimo2.attention.head_count"] = 1u << 30; u32["mimo2.attention.key_length"] = 1u << 30; }},
      {"more embedding rows than an int holds", "token embeddings",
       [&] { add["token_embd.weight"] = {4096, 1ull << 31, 1, 1}; }},
      {"no layer with routed experts", "routed experts",
       [&] {
         for (int l = 0; l < cfg->n_layer; ++l) {
           const std::string b = "blk." + std::to_string(l) + ".";
           hide.insert(b + "ffn_gate_inp.weight");
           add[b + "ffn_up.weight"] = {4096, 16384, 1, 1};
         }
       }},
  };
  for (const auto& c : cases) {
    hide.clear(); add.clear(); u32.clear(); str.clear();
    c.change();
    if (ReadConfig(m, &error)) {
      std::printf("FAIL: accepted %s\n", c.what);
      fail = 1;
    } else if (error.find(c.expect) == std::string::npos) {
      std::printf("FAIL: refused %s for another reason: %s\n", c.what, error.c_str());
      fail = 1;
    } else {
      std::printf("PASS: refuses %s (%s)\n", c.what, error.c_str());
    }
  }
  hide.clear(); add.clear(); u32.clear(); str.clear();
  hide.insert("blk." + std::to_string(cfg->n_layer) + ".nextn.eh_proj.weight");
  const auto no_mtp = ReadConfig(m, &error);
  if (!no_mtp || no_mtp->mtp) {
    std::printf("FAIL: without the NextN projection the model must load without MTP\n");
    fail = 1;
  } else {
    std::printf("PASS: loads without MTP when the NextN projection is missing\n");
  }
  if (sidecar) {
    TensorShapes side_all;
    if (!read_shapes(sidecar, side_all, nullptr)) {
      std::printf("FAIL: cannot read %s\n", sidecar);
      return 1;
    }
    const std::string pre = "blk." + std::to_string(cfg->n_layer) + ".";
    TensorShapes model_nextn, side;
    for (const auto& [n, d] : shapes) if (n.rfind(pre, 0) == 0) model_nextn[n] = d;
    for (const auto& [n, d] : side_all) if (n.rfind(pre, 0) == 0) side[n] = d;
    const std::string ok = CheckNextnSidecar(*cfg, model_nextn, side);
    std::printf("%s: the sidecar's NextN layer (%zu tensors) matches the model file's%s%s\n", ok.empty() ? "PASS" : "FAIL",
                side.size(), ok.empty() ? "" : ": ", ok.c_str());
    fail |= !ok.empty();
    struct SideCase {
      const char* what;
      const char* expect;
      std::function<void(Config&, TensorShapes&)> change;
    };
    const SideCase side_cases[] = {
        {"another width", "attn_qkv", [&](Config&, TensorShapes& t) { t[pre + "attn_qkv.weight"][1] += 192; }},
        {"a missing tensor", "has no", [&](Config&, TensorShapes& t) { t.erase(pre + "ffn_down.weight"); }},
        {"an extra tensor", "has not", [&](Config&, TensorShapes& t) { t[pre + "nextn.embed_tokens.weight"] = {4096, 152576, 1, 1}; }},
        {"a model file without a NextN layer", "no complete NextN layer", [&](Config& c, TensorShapes&) { c.mtp = false; }},
    };
    for (const auto& c : side_cases) {
      Config model = *cfg;
      TensorShapes t = side;
      c.change(model, t);
      const std::string why = CheckNextnSidecar(model, model_nextn, t);
      const bool pass = !why.empty() && why.find(c.expect) != std::string::npos;
      std::printf("%s: refuses a sidecar with %s (%s)\n", pass ? "PASS" : "FAIL", c.what, why.c_str());
      fail |= !pass;
    }
  } else {
    std::printf("SKIP: no --sidecar, CheckNextnSidecar not checked\n");
  }
  gguf_free(first);
  return fail;
}
