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
#include "tokenizer_load.hpp"

namespace mt = gufo::models::mimo_v26;

static std::string Join(const std::vector<std::int32_t>& ids) {
  std::string s;
  for (auto id : ids) { if (!s.empty()) s += ' '; s += std::to_string(id); }
  return s;
}

int main(int argc, char** argv) {
  if (argc != 5) { fprintf(stderr, "usage: see source\n"); return 2; }
  const auto tok = mimo_tests::LoadTokenizer(argv[1]);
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
