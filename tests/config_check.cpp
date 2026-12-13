// CPU check of ReadConfig on a real GGUF: the configuration it reads equals the original config.json
// (tests/data/hf-config-expected.txt, written by make_config_expected.py), and it refuses files the engine
// can't run. Reads metadata and tensor shapes only, no weights.
// Usage: config_check EXPECTED_TXT SHARD [SHARD...]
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
  if (argc < 3) {
    std::fprintf(stderr, "usage: config_check EXPECTED_TXT SHARD [SHARD...]\n");
    return 2;
  }
  std::map<std::string, std::vector<std::uint64_t>> shapes;
  gguf_context* first = nullptr;
  for (int i = 2; i < argc; ++i) {
    ggml_context* meta = nullptr;
    gguf_context* g = gguf_init_from_file(argv[i], {true, &meta});
    if (!g) {
      std::fprintf(stderr, "FAIL: cannot read %s\n", argv[i]);
      return 1;
    }
    for (int64_t t = 0; t < gguf_get_n_tensors(g); ++t) {
      const ggml_tensor* x = ggml_get_tensor(meta, gguf_get_tensor_name(g, t));
      shapes[x->name] = {(std::uint64_t)x->ne[0], (std::uint64_t)x->ne[1], (std::uint64_t)x->ne[2],
                         (std::uint64_t)x->ne[3]};
    }
    ggml_free(meta);
    if (i == 2) first = g; else gguf_free(g);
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

  struct Case {
    const char* what;
    std::function<void()> change;
  };
  const Case cases[] = {
      {"another architecture", [&] { str["general.architecture"] = "mimo3"; }},
      {"softmax routing", [&] { u32["mimo2.expert_gating_func"] = 1; }},
      {"grouped routing", [&] { u32["mimo2.expert_group_count"] = 8; }},
      {"sinks missing on a sliding-window layer", [&] { hide.insert("blk.1.attn_sinks.weight"); }},
      {"sinks on a full-attention layer", [&] { add["blk.5.attn_sinks.weight"] = {64, 1, 1, 1}; }},
      {"experts missing on a routed layer", [&] { hide.insert("blk.7.ffn_gate_exps.weight"); }},
      {"no output", [&] { hide.insert("output.weight"); }},
      {"EOS outside the vocabulary", [&] { u32["tokenizer.ggml.eos_token_id"] = 1u << 20; }},
  };
  for (const auto& c : cases) {
    hide.clear(); add.clear(); u32.clear(); str.clear();
    c.change();
    if (ReadConfig(m, &error)) {
      std::printf("FAIL: accepted %s\n", c.what);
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
  gguf_free(first);
  return fail;
}
