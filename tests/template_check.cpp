// Standalone check of the chat template port against the Jinja reference
// (tests/reference/render_template.py output) and, through the tokenizer,
// against llama-tokenize of the reference text (special parsing on).
//
// Usage: template_check MODEL_FIRST_SHARD CASES.json REF.txt REF_TOKENS.txt
// Builds each case into a Gufo ChatRequest the way the host does (content
// parts joined with image offsets, reasoning_content as thought, tool-call
// arguments as name/value pairs, tools as definition_json).
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "json_stub.hpp"
#include "tokenizer_load.hpp"

namespace mt = gufo::models::mimo_v26;
namespace ext = gufo::ext;
using gufo::json::Value;

static std::string ReadFile(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(std::string("cannot read ") + path);
  std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

static ext::ChatRole Role(const std::string& r) {
  if (r == "system") return ext::ChatRole::kSystem;
  if (r == "developer") return ext::ChatRole::kDeveloper;
  if (r == "user") return ext::ChatRole::kUser;
  if (r == "assistant") return ext::ChatRole::kAssistant;
  if (r == "tool") return ext::ChatRole::kTool;
  throw std::runtime_error("unknown role " + r);
}

static ext::ChatRequest Build(const Value& c) {
  ext::ChatRequest request;
  if (const auto* tools = c.find("tools"))
    for (const auto& tool : tools->items()) {
      ext::ChatTool t;
      t.name = tool.find("function")->find("name")->str();
      t.definition_json = tool.dump(Value::Numbers::kAsParsed);
      request.tools.push_back(std::move(t));
    }
  if (const auto* thinking = c.find("enable_thinking")) request.reasoning.enabled = thinking->as_bool();
  for (const auto& m : c.find("messages")->items()) {
    ext::ChatMessage message;
    message.role = Role(m.find("role")->str());
    const auto* content = m.find("content");
    if (content && content->is_string()) {
      message.content = content->str();
    } else if (content && content->is_array()) {
      for (const auto& part : content->items()) {
        if (part.find("image_url")) message.images.push_back({message.content.size(), nullptr});
        else message.content += part.find("text")->str();
      }
    }
    if (const auto* r = m.find("reasoning_content")) message.thought = r->str();
    if (const auto* calls = m.find("tool_calls"))
      for (const auto& call : calls->items()) {
        ext::ChatMessage::ToolCall tc;
        tc.id = call.find("id")->str();
        tc.name = call.find("function")->find("name")->str();
        for (const auto& [name, value] : call.find("function")->find("arguments")->members())
          tc.arguments.push_back({name, value.is_string() ? value.str() : value.dump(Value::Numbers::kAsParsed),
                                  value.is_string()});
        message.tool_calls.push_back(std::move(tc));
      }
    request.messages.push_back(std::move(message));
  }
  return request;
}

int main(int argc, char** argv) {
  if (argc != 5) { fprintf(stderr, "usage: template_check MODEL CASES REF REF_TOKENS\n"); return 2; }
  const auto tok = mimo_tests::LoadTokenizer(argv[1]);
  const auto cases = gufo::json::parse(ReadFile(argv[2]));
  const std::string ref = ReadFile(argv[3]);
  std::ifstream tf(argv[4]);
  std::vector<std::string> ref_tokens;
  for (std::string line; std::getline(tf, line);) ref_tokens.push_back(line);
  int bad = 0, n = 0;
  for (const auto& c : cases.items()) {
    const std::string name = c.find("name")->str();
    const std::string head = "### " + name + "\n";
    const auto b = ref.find(head);
    const auto e = ref.find("\n### END\n", b);
    if (b == std::string::npos || e == std::string::npos) { printf("FAIL %s: no reference\n", name.c_str()); ++bad; continue; }
    const std::string expected = ref.substr(b + head.size(), e - b - head.size());
    const auto* agp = c.find("add_generation_prompt");
    const auto pieces = mt::RenderChat(Build(c), agp ? agp->as_bool() : true);
    const std::string got = mt::JoinPieces(pieces);
    if (got != expected) {
      std::size_t at = 0;
      while (at < got.size() && at < expected.size() && got[at] == expected[at]) ++at;
      printf("FAIL %s: text differs at byte %zu\n  ours: %s\n  ref:  %s\n", name.c_str(), at,
             got.substr(at, 80).c_str(), expected.substr(at, 80).c_str());
      ++bad;
    }
    std::vector<std::pair<std::string_view, bool>> views;
    for (const auto& p : pieces) views.emplace_back(p.text, p.framing);
    std::string ids;
    for (auto id : tok->EncodePieces(views)) { if (!ids.empty()) ids += ' '; ids += std::to_string(id); }
    if (static_cast<std::size_t>(n) >= ref_tokens.size() || ids != ref_tokens[n]) {
      printf("FAIL %s: tokens differ\n  ours: %.200s\n  ref:  %.200s\n", name.c_str(), ids.c_str(),
             static_cast<std::size_t>(n) < ref_tokens.size() ? ref_tokens[n].c_str() : "(missing)");
      ++bad;
    }
    ++n;
  }
  printf("%s: %d conversations, %d failures\n", bad ? "FAIL" : "PASS", n, bad);
  return bad ? 1 : 0;
}
