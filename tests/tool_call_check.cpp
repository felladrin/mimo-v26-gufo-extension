// Round trip of MiMo's tool-call spelling through the host's parser: calls
// rendered by RenderChat (the template's render_tool_calls) must scan back
// with Gufo's ScanQwenToolCall (extracted by extract_qwen_scanner.sh) into the
// same names and values, and ToolGrammar() must spell what RenderChat writes.
// Usage: tool_call_check   (built by run_tool_call_check.sh)
#include <cstdio>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "json_stub.hpp"
#include "qwen_scanner.inc"

namespace mt = gufo::models::mimo_v26;
namespace ext = gufo::ext;

static int failures = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      ++failures;                                \
      printf("FAIL line %d: ", __LINE__);        \
      printf(__VA_ARGS__);                       \
      printf("\n");                              \
    }                                            \
  } while (0)

using Args = std::vector<ext::ChatMessage::ToolArgument>;

// The text an assistant turn with these calls renders after "</think>".
static std::string Render(const std::vector<std::pair<std::string, Args>>& calls) {
  ext::ChatRequest request;
  ext::ChatMessage message;
  message.role = ext::ChatRole::kAssistant;
  for (const auto& [name, args] : calls) {
    ext::ChatMessage::ToolCall call;
    call.name = name;
    call.arguments = args;
    message.tool_calls.push_back(call);
  }
  request.messages.push_back(message);
  const std::string text = mt::JoinPieces(mt::RenderChat(request, false));
  const auto at = text.find("</think>") + 8;
  return text.substr(at, text.size() - at - mt::kImEnd.size());
}

// Scans every call in `text` as the host does, call after call.
static std::vector<host_qwen::QwenToolCallScan> ScanAll(std::string_view text) {
  std::vector<host_qwen::QwenToolCallScan> out;
  while (!text.empty()) {
    auto scan = host_qwen::ScanQwenToolCall(text);
    if (!scan.matched || !scan.call || !scan.call->complete) {
      out.push_back(std::move(scan));
      break;
    }
    text.remove_prefix(scan.end);
    out.push_back(std::move(scan));
  }
  return out;
}

static void RoundTrip(const char* label, const Args& args, bool expect_ok = true) {
  const std::string text = Render({{"f", args}});
  const auto scans = ScanAll(text);
  const bool complete = scans.size() == 1 && scans[0].call && scans[0].call->complete &&
                        scans[0].end == text.size();
  if (!expect_ok) {
    const bool same = complete && scans[0].call->parameters.size() == args.size() &&
                      scans[0].call->parameters[0].value == args[0].value;
    CHECK(!same, "%s: expected the known loss, got an exact round trip", label);
    printf("known limitation %s: %s\n", label,
           complete ? ("value read as \"" + scans[0].call->parameters[0].value + "\"").c_str()
                    : "call not complete");
    return;
  }
  CHECK(complete, "%s: call not complete in %s", label, text.c_str());
  if (!complete) return;
  const auto& call = *scans[0].call;
  CHECK(call.name == "f", "%s: name %s", label, call.name.c_str());
  CHECK(call.parameters.size() == args.size(), "%s: %zu parameters", label, call.parameters.size());
  for (std::size_t i = 0; i < args.size() && i < call.parameters.size(); ++i) {
    CHECK(call.parameters[i].name == args[i].name, "%s: parameter name %s", label,
          call.parameters[i].name.c_str());
    const std::string expected =
        args[i].is_string ? args[i].value : std::string();  // JSON values: checked below
    if (args[i].is_string)
      CHECK(call.parameters[i].value == expected, "%s: value [%s] want [%s]", label,
            call.parameters[i].value.c_str(), expected.c_str());
    else
      CHECK(gufo::json::parse(call.parameters[i].value).dump() == gufo::json::parse(args[i].value).dump(),
            "%s: JSON value [%s] want [%s]", label, call.parameters[i].value.c_str(), args[i].value.c_str());
  }
}

int main() {
  // The grammar spells what the template writes.
  const auto& g = mt::ToolGrammar();
  const std::string spelled = g.open + g.name_prefix + "f" + g.name_suffix + g.tagged->parameter_open + "k" +
                              g.tagged->raw_value_open + "v" + g.tagged->value_close + g.close;
  const std::string rendered = Render({{"f", {{"k", "v", true}}}});
  CHECK(spelled == rendered, "grammar spells %s, template renders %s", spelled.c_str(), rendered.c_str());
  CHECK(g.tagged->raw_value_open == g.tagged->typed_value_open, "typed and raw openers differ");

  RoundTrip("string", {{"city", "Paris", true}});
  RoundTrip("two strings", {{"city", "São Paulo", true}, {"units", "celsius", true}});
  RoundTrip("inner newlines", {{"code", "def f():\n    return 1", true}});
  RoundTrip("trailing newline", {{"text", "line\n", true}});
  RoundTrip("markup inside", {{"html", "<b>bold</b> <parameter=x> </function", true}});
  RoundTrip("json values", {{"n", "3", false}, {"o", "{\"a\": [1, 2.5, null]}", false}, {"b", "true", false}});
  RoundTrip("empty string", {{"s", "", true}});
  RoundTrip("no arguments", {});
  // A compact value that begins with a newline reads as Qwen's framed form.
  RoundTrip("leading newline", {{"text", "\nindented", true}}, false);
  RoundTrip("framed-looking", {{"text", "\nboth\n", true}}, false);

  // Parallel calls, back to back as the template writes them.
  const std::string two = Render({{"a", {{"x", "1", true}}}, {"b", {{"y", "2", true}}}});
  const auto scans = ScanAll(two);
  CHECK(scans.size() == 2 && scans[0].call && scans[0].call->complete && scans[1].call &&
            scans[1].call->complete && scans[0].call->name == "a" && scans[1].call->name == "b",
        "parallel calls in %s", two.c_str());
  printf("%s: %d failures\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
