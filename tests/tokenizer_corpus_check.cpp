// Standalone check of the tokenizer against llama-tokenize references.
// Usage:
//   tokenizer_corpus_check MODEL plain|special CORPUS.txt REF.txt
//     CORPUS: one escaped case per line (cases.hpp ReadCorpus); REF: one line
//     of ids per case (plain: llama-tokenize --no-parse-special, special:
//     with special parsing). Exit 1 on the first mismatch report.
//   tokenizer_corpus_check MODEL plain|special --file TEXT
//     prints the ids of the whole file, space-separated.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "cases.hpp"
#include "gguf.h"
#include "tokenizer.hpp"

namespace mt = gufo::models::mimo_v26;

static std::unique_ptr<mt::Tokenizer> Load(const char* path) {
  gguf_init_params p = {true, nullptr};
  gguf_context* g = gguf_init_from_file(path, p);
  if (!g) { fprintf(stderr, "cannot read %s\n", path); std::exit(2); }
  const auto key = [&](const char* k) {
    const int64_t id = gguf_find_key(g, k);
    if (id < 0) { fprintf(stderr, "missing %s\n", k); std::exit(2); }
    return id;
  };
  if (std::string(gguf_get_val_str(g, key("tokenizer.ggml.pre"))) != "qwen2") {
    fprintf(stderr, "pre-tokenizer is not qwen2\n"); std::exit(2);
  }
  std::vector<std::string> tokens, merges;
  std::vector<std::int32_t> types;
  const int64_t t = key("tokenizer.ggml.tokens");
  for (size_t i = 0; i < gguf_get_arr_n(g, t); ++i) tokens.emplace_back(gguf_get_arr_str(g, t, i));
  const int64_t m = key("tokenizer.ggml.merges");
  for (size_t i = 0; i < gguf_get_arr_n(g, m); ++i) merges.emplace_back(gguf_get_arr_str(g, m, i));
  const int64_t ty = key("tokenizer.ggml.token_type");
  const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(g, ty));
  types.assign(data, data + gguf_get_arr_n(g, ty));
  const auto eos = gguf_get_val_u32(g, key("tokenizer.ggml.eos_token_id"));
  gguf_free(g);
  std::string error;
  auto tok = mt::Tokenizer::FromVocabulary(std::move(tokens), merges, types,
                                           static_cast<std::int32_t>(eos), &error);
  if (!tok) { fprintf(stderr, "tokenizer: %s\n", error.c_str()); std::exit(2); }
  return tok;
}

static std::string Join(const std::vector<std::int32_t>& ids) {
  std::string s;
  for (auto id : ids) { if (!s.empty()) s += ' '; s += std::to_string(id); }
  return s;
}

int main(int argc, char** argv) {
  if (argc != 5) { fprintf(stderr, "usage: see source\n"); return 2; }
  const auto tok = Load(argv[1]);
  const bool special = std::string(argv[2]) == "special";
  const auto encode = [&](const std::string& text) {
    return special ? tok->EncodeWithSpecial(text) : tok->Encode(text);
  };
  if (std::string(argv[3]) == "--file") {
    std::ifstream f(argv[4], std::ios::binary);
    std::stringstream ss; ss << f.rdbuf();
    printf("%s\n", Join(encode(ss.str())).c_str());
    return 0;
  }
  const auto corpus = mimo_tests::ReadCorpus(argv[3]);
  std::ifstream rf(argv[4]);
  std::vector<std::string> ref;
  for (std::string line; std::getline(rf, line);) {
    std::istringstream is(line); std::vector<std::int32_t> v; for (int x; is >> x;) v.push_back(x);
    ref.push_back(Join(v));
  }
  if (ref.size() != corpus.size()) {
    printf("FAIL: %zu cases, %zu reference lines\n", corpus.size(), ref.size()); return 1;
  }
  int bad = 0;
  for (size_t i = 0; i < corpus.size(); ++i) {
    const auto got = Join(encode(corpus[i]));
    if (got != ref[i]) {
      ++bad;
      printf("MISMATCH case %zu\n  ours: %s\n  ref:  %s\n", i + 1, got.c_str(), ref[i].c_str());
    }
  }
  printf("%s: %zu cases, %d mismatches\n", bad ? "FAIL" : "PASS", corpus.size(), bad);
  return bad ? 1 : 0;
}
