// Standalone check of the chat template port against the Jinja reference
// (tests/reference/render_template.py output) and, through the tokenizer,
// against llama-tokenize of the reference text (special parsing on).
//
// Usage: template_check MODEL_FIRST_SHARD CASES.json REF.txt REF_TOKENS.txt
// Builds each case into a Gufo ChatRequest the way the host does (content
// parts joined with image offsets, reasoning_content as thought, tool-call
// arguments as name/value pairs, tools as definition_json).
// One intended difference from the Jinja: with thinking on, the generation
// prompt also opens <think> (RenderChat), so the reference gets that token.
// The history checks then render an answer back into the next prompt.
#include <cstdio>
#include <algorithm>
#include <fstream>
#include <optional>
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

// What the host makes of an answer, per its contract for the output states
// (Gufo SDK 0.45.0, include/gufo/ext/changes/0.2/reasoning-delimiters.md):
// with kThought the prompt opened reasoning, an opener the model repeats is
// dropped and the text before </think> is the thought; with kAuto reasoning
// starts only when the answer begins with <think>; with kTextAfterThought the
// answer is content. HostSplit re-implements that rule.
struct Split {
  std::string thought, content;
};

static Split HostSplit(std::string answer, ext::InitialOutputState state) {
  const std::string open(mt::kThinkOpen), close(mt::kThinkClose);
  const auto lead = answer.find_first_not_of(" \t\r\n");
  const bool starts_open = lead != std::string::npos && answer.compare(lead, open.size(), open) == 0;
  bool reasoning = state == ext::InitialOutputState::kThought;
  if (state != ext::InitialOutputState::kTextAfterThought && starts_open) {
    answer.erase(0, lead + open.size());
    reasoning = true;
  }
  if (!reasoning) return {"", answer};
  const auto end = answer.find(close);
  if (end == std::string::npos) return {answer, ""};
  return {answer.substr(0, end), answer.substr(end + close.size())};
}

// A thought the model wrote without opening <think> at about 84K tokens,
// ended by </think> (a reply from a long agent session, on 0.1.4's attention).
static constexpr const char* kSkippedOpenerThought =
    "So `err.Error()` = `e.Message` = the server's Description. So the message for count=-1 on v4 client: "
    "\"This 'admin' API is not supported by server in 'mode-server-xl'\". For v3 client: \"Unexpected client "
    "'admin' API version found 'v3', expected 'v4', please downgrade the client to older releases\".\n\n"
    "Wait, careful: the server's own madmin.AdminAPIVersion. The minio server vendors madmin-go \u2014 which "
    "version? Let's check minio's go.mod for madmin-go version and whether it's v3 or v4... Actually "
    "`madmin.AdminAPIVersion` on the server side: the server imports `github.com/minio/madmin-go/v3`? Let's check.";

static std::string Ids(const std::vector<std::int32_t>& v) {
  std::string s;
  for (auto id : v) { if (!s.empty()) s += ' '; s += std::to_string(id); }
  return s;
}

static std::vector<std::int32_t> Tokens(const mt::Tokenizer& tok, const std::vector<mt::PromptPiece>& pieces) {
  std::vector<std::pair<std::string_view, bool>> views;
  for (const auto& p : pieces) views.emplace_back(p.text, p.framing);
  return tok.EncodePieces(views);
}

// A turn rendered back must start with the prompt it answered plus the tokens
// the model wrote, or the server cannot keep the next request's cache.
static int HistoryChecks(const mt::Tokenizer& tok) {
  struct Case {
    const char* name;
    std::optional<bool> thinking;
    std::string answer;           // the model's text after the generation prompt
    std::string thought, content;  // what the client must receive
    bool reusable;                 // the rendered turn reproduces the answer
  };
  const std::string close(mt::kThinkClose);
  const std::vector<Case> cases = {
      {"thought without opener (long agent session)", std::nullopt,
       std::string(kSkippedOpenerThought) + close + "I will read go.mod next.", kSkippedOpenerThought,
       "I will read go.mod next.", true},
      {"thought without opener, thinking on explicitly", true, "Short plan." + close + "Answer.", "Short plan.",
       "Answer.", true},
      {"no thought", std::nullopt, close + "Hello.", "", "Hello.", true},
      {"thinking off", false, "Hello.", "", "Hello.", true},
      // The model repeats the opener the prompt wrote: the client still gets the
      // same split, but the rendered turn has one <think>, so that turn's cache
      // is lost as it was before.
      {"repeated opener", std::nullopt, std::string(mt::kThinkOpen) + "Plan." + close + "Answer.", "Plan.", "Answer.",
       false},
  };
  int bad = 0;
  for (const auto& c : cases) {
    ext::ChatRequest first;
    if (c.thinking) first.reasoning.enabled = *c.thinking;
    ext::ChatMessage user;
    user.role = ext::ChatRole::kUser;
    user.content = "Which madmin-go version does the server use?";
    first.messages.push_back(user);
    const auto prompt = mt::RenderChat(first);
    const auto split = HostSplit(c.answer, mt::InitialOutput(first));
    bool ok = split.thought == c.thought && split.content == c.content;
    if (!ok)
      printf("FAIL history %s: split thought=[%.60s] content=[%.60s]\n", c.name, split.thought.c_str(),
             split.content.c_str());
    ext::ChatRequest next = first;
    ext::ChatMessage reply;
    reply.role = ext::ChatRole::kAssistant;
    reply.thought = split.thought;
    reply.content = split.content;
    next.messages.push_back(reply);
    user.content = "Go on.";
    next.messages.push_back(user);
    const auto rendered = mt::RenderChat(next);
    const std::string expected_text = mt::JoinPieces(prompt) + c.answer;
    const std::string got_text = mt::JoinPieces(rendered);
    auto expected_ids = Tokens(tok, prompt);
    const std::vector<std::pair<std::string_view, bool>> answer_piece{{c.answer, true}};
    const auto answer_ids = tok.EncodePieces(answer_piece);
    expected_ids.insert(expected_ids.end(), answer_ids.begin(), answer_ids.end());
    const auto got_ids = Tokens(tok, rendered);
    const bool text_prefix = got_text.compare(0, expected_text.size(), expected_text) == 0;
    const bool token_prefix = got_ids.size() >= expected_ids.size() &&
                              std::equal(expected_ids.begin(), expected_ids.end(), got_ids.begin());
    if (text_prefix != c.reusable || token_prefix != c.reusable) {
      std::size_t at = 0;
      while (at < got_text.size() && at < expected_text.size() && got_text[at] == expected_text[at]) ++at;
      printf("FAIL history %s: rendered turn %s the answer (text %d, tokens %d), first difference at byte %zu\n"
             "  rendered: %.80s\n  answered: %.80s\n  ids: %.120s\n",
             c.name, c.reusable ? "does not reproduce" : "unexpectedly reproduces", text_prefix, token_prefix, at,
             got_text.substr(at).c_str(), expected_text.substr(at).c_str(), Ids(got_ids).c_str());
      ok = false;
    }
    if (!ok) ++bad;
  }
  printf("%s: %zu history cases, %d failures\n", bad ? "FAIL" : "PASS", cases.size(), bad);
  return bad;
}

int main(int argc, char** argv) {
  if (argc != 5) { fprintf(stderr, "usage: template_check MODEL CASES REF REF_TOKENS\n"); return 2; }
  const auto tok = mimo_tests::LoadTokenizer(argv[1]);
  const auto cases = gufo::json::parse(ReadFile(argv[2]));
  const std::string ref = ReadFile(argv[3]);
  std::ifstream tf(argv[4]);
  std::vector<std::string> ref_tokens;
  for (std::string line; std::getline(tf, line);) ref_tokens.push_back(line);
  const std::vector<std::pair<std::string_view, bool>> open_piece{{mt::kThinkOpen, true}};
  const auto open_ids = tok->EncodePieces(open_piece);
  if (open_ids.size() != 1) { printf("FAIL <think> is not one token\n"); return 1; }
  const auto think_open = open_ids[0];
  int bad = 0, n = 0;
  for (const auto& c : cases.items()) {
    const std::string name = c.find("name")->str();
    const std::string head = "### " + name + "\n";
    const auto b = ref.find(head);
    const auto e = ref.find("\n### END\n", b);
    if (b == std::string::npos || e == std::string::npos) { printf("FAIL %s: no reference\n", name.c_str()); ++bad; continue; }
    std::string expected = ref.substr(b + head.size(), e - b - head.size());
    const auto* agp = c.find("add_generation_prompt");
    const auto request = Build(c);
    const bool opened = (!agp || agp->as_bool()) && !mt::ThinkingOff(request);
    if (opened) expected += mt::kThinkOpen;
    const auto pieces = mt::RenderChat(request, agp ? agp->as_bool() : true);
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
    std::string expected_ids = static_cast<std::size_t>(n) < ref_tokens.size() ? ref_tokens[n] : "(missing)";
    if (opened) expected_ids += " " + std::to_string(think_open);
    if (static_cast<std::size_t>(n) >= ref_tokens.size() || ids != expected_ids) {
      printf("FAIL %s: tokens differ\n  ours: %.200s\n  ref:  %.200s\n", name.c_str(), ids.c_str(), expected_ids.c_str());
      ++bad;
    }
    ++n;
  }
  printf("%s: %d conversations, %d failures\n", bad ? "FAIL" : "PASS", n, bad);
  const int history_bad = HistoryChecks(*tok);
  return bad || history_bad ? 1 : 0;
}
