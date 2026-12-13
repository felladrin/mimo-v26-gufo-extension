#pragma once

// Builds the tokenizer from a GGUF with ggml's gguf reader, for standalone
// checks that do not link Gufo's GGUF reader.
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "tokenizer.hpp"

namespace mimo_tests {

namespace mt = gufo::models::mimo_v26;

inline std::unique_ptr<mt::Tokenizer> LoadTokenizer(const char* path) {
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

}  // namespace mimo_tests
