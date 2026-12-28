#include "chat_template.hpp"

#include <charconv>
#include <cstdlib>
#include <gufo/ext/json.hpp>
#include <stdexcept>

namespace gufo::models::mimo_v26 {
namespace {

using Numbers = json::Value::Numbers;

constexpr std::string_view kToolsIntro =
    "You are provided with the following tools:\n\n<tools>";
constexpr std::string_view kToolsOutro = "\n</tools>";

class Builder {
public:
  void Frame(std::string_view text) { Add(text, true); }
  void Text(std::string_view text) { Add(text, false); }
  std::vector<PromptPiece> Take() { return std::move(pieces_); }

private:
  void Add(std::string_view text, bool framing) {
    if (text.empty())
      return;
    if (!pieces_.empty() && pieces_.back().framing == framing)
      pieces_.back().text.append(text);
    else
      pieces_.push_back({std::string(text), framing});
  }
  std::vector<PromptPiece> pieces_;
};

// A float as Python's repr writes it: the shortest round-trip digits, fixed
// notation for decimal exponents -4 through 15 (integral values end in
// ".0"), otherwise d.ddde+XX with at least two exponent digits.
std::string PythonFloat(double value) {
  char buffer[64];
  const auto [end, error] = std::to_chars(buffer, buffer + sizeof(buffer),
                                          value, std::chars_format::scientific);
  if (error != std::errc{})
    throw std::runtime_error("JSON number serialization failed");
  const std::string_view text(buffer, end - buffer);
  const auto e = text.find('e');
  const bool negative = text.front() == '-';
  std::string digits;
  for (const char c : text.substr(0, e))
    if (c >= '0' && c <= '9')
      digits += c;
  const int exponent = std::stoi(std::string(text.substr(e + 1)));
  std::string out = negative ? "-" : "";
  if (exponent < -4 || exponent >= 16) {
    out += digits[0];
    if (digits.size() > 1) {
      out += '.';
      out += digits.substr(1);
    }
    out += exponent < 0 ? "e-" : "e+";
    const std::string magnitude = std::to_string(std::abs(exponent));
    if (magnitude.size() < 2)
      out += '0';
    out += magnitude;
  } else if (exponent < 0) {
    out += "0.";
    out.append(static_cast<std::size_t>(-exponent - 1), '0');
    out += digits;
  } else {
    const auto integral = static_cast<std::size_t>(exponent) + 1;
    if (digits.size() <= integral) {
      out += digits;
      out.append(integral - digits.size(), '0');
      out += ".0";
    } else {
      out += digits.substr(0, integral);
      out += '.';
      out += digits.substr(integral);
    }
  }
  return out;
}

// Jinja's `tojson(ensure_ascii=False)` as the model saw it: Python's
// json.dumps of the value Python's json.loads read. Integers keep their
// digits; other numbers are Python floats (1e-3 is 0.001, 1E5 is 100000.0),
// which neither of Gufo's number spellings reproduces. Strings and layout are
// Gufo's tojson, which matches Python's.
// NOLINTNEXTLINE(misc-no-recursion)
void PythonJson(const json::Value& value, std::string& out) {
  if (value.is_number()) {
    const std::string token = value.dump(Numbers::kAsParsed);
    if (token.find_first_of(".eE") == std::string::npos)
      out += token == "-0" ? "0" : token;
    else
      out += PythonFloat(value.as_double());
  } else if (value.is_array()) {
    out += '[';
    bool first = true;
    for (const auto& item : value.items()) {
      if (!first)
        out += ", ";
      first = false;
      PythonJson(item, out);
    }
    out += ']';
  } else if (value.is_object()) {
    out += '{';
    bool first = true;
    for (const auto& [key, item] : value.members()) {
      if (!first)
        out += ", ";
      first = false;
      out += json::Value(key).tojson();
      out += ": ";
      PythonJson(item, out);
    }
    out += '}';
  } else {
    out += value.tojson();
  }
}

std::string PythonJson(const json::Value& value) {
  std::string out;
  PythonJson(value, out);
  return out;
}

// `tool | tojson(ensure_ascii=False)` of the whole tool entry. Gufo's
// definition_json is that entry ({"type": "function", "function": {...}}).
std::string ToolDefinition(const ext::ChatTool& tool) {
  if (!tool.definition_json.empty())
    return PythonJson(json::parse(tool.definition_json));
  auto function = json::Value::object();
  function["name"] = json::Value(tool.name);
  function["description"] = json::Value(tool.description);
  function["parameters"] = tool.parameters_json.empty()
                               ? json::Value::object()
                               : json::parse(tool.parameters_json);
  auto entry = json::Value::object();
  entry["type"] = json::Value("function");
  entry["function"] = std::move(function);
  return PythonJson(entry);
}

void Tools(Builder& out, const std::vector<ext::ChatTool>& tools) {
  out.Frame(kToolsIntro);
  for (const auto& tool : tools) {
    out.Frame("\n");
    out.Text(ToolDefinition(tool));
  }
  out.Frame(kToolsOutro);
}

// The template's render_tool_calls: one compact Qwen3-Coder call per tool
// call; string values raw, others `tojson`.
void ToolCalls(Builder& out, const ext::ChatMessage& message) {
  for (const auto& call : message.tool_calls) {
    out.Frame("<tool_call><function=");
    out.Text(call.name);
    out.Frame(">");
    for (const auto& argument : call.arguments) {
      out.Frame("<parameter=");
      out.Text(argument.name);
      out.Frame(">");
      if (argument.is_string) {
        out.Text(argument.value);
      } else {
        out.Text(PythonJson(json::parse(argument.value)));
      }
      out.Frame("</parameter>");
    }
    out.Frame("</function></tool_call>");
  }
}

// Client text with kImageMarker at each image's byte offset, as the
// template's render_content writes image items.
void Content(Builder& out, const ext::ChatMessage& message) {
  const std::string_view content = message.content;
  std::size_t at = 0;
  for (const auto& image : message.images) {
    if (image.offset < at || image.offset > content.size())
      throw std::invalid_argument("image offsets are out of order");
    out.Text(content.substr(at, image.offset - at));
    out.Frame(kImageMarker);
    at = image.offset;
  }
  out.Text(content.substr(at));
}

std::string_view RoleName(ext::ChatRole role) {
  switch (role) {
    case ext::ChatRole::kSystem:
    // As llama.cpp (common/chat.cpp map_developer_role_to_system).
    case ext::ChatRole::kDeveloper:
      return "system";
    case ext::ChatRole::kUser:
      return "user";
    case ext::ChatRole::kAssistant:
      return "assistant";
    case ext::ChatRole::kTool:
      return "tool";
  }
  throw std::invalid_argument("unknown chat role");
}

}  // namespace

bool ThinkingOff(const ext::ChatRequest& request) {
  return request.reasoning.enabled.has_value() && !*request.reasoning.enabled;
}

const sampling::JsonConstraint::ToolSyntax& ToolGrammar() {
  static const sampling::JsonConstraint::ToolSyntax syntax{
      .open = "<tool_call>",
      .name_prefix = "<function=",
      .name_suffix = ">",
      .close = "</function></tool_call>",
      .tagged =
          sampling::JsonConstraint::TaggedArguments{
              .parameter_open = "<parameter=",
              .raw_value_open = ">",
              .typed_value_open = ">",
              .value_close = "</parameter>",
          },
      .reasoning_header = true,
  };
  return syntax;
}

ext::InitialOutputState InitialOutput(const ext::ChatRequest& request) {
  return ThinkingOff(request) ? ext::InitialOutputState::kTextAfterThought
                              : ext::InitialOutputState::kThought;
}

std::vector<PromptPiece> RenderChat(const ext::ChatRequest& request,
                                    bool add_generation_prompt) {
  Builder out;
  if (!request.tools.empty()) {
    out.Frame(kImStart);
    out.Frame("system\n");
    Tools(out, request.tools);
    out.Frame(kImEnd);
  }
  for (const auto& message : request.messages) {
    out.Frame(kImStart);
    if (message.role == ext::ChatRole::kAssistant) {
      out.Frame("assistant\n");
      out.Frame(kThinkOpen);
      out.Text(message.thought);
      out.Frame(kThinkClose);
      Content(out, message);
      ToolCalls(out, message);
    } else {
      out.Frame(RoleName(message.role));
      out.Frame("\n");
      Content(out, message);
      // Server-written instructions (response format, tool use).
      out.Text(message.framing_suffix);
    }
    out.Frame(kImEnd);
  }
  if (add_generation_prompt) {
    out.Frame(kImStart);
    out.Frame("assistant\n");
    // The reference template leaves <think> to the model. With 0.1.4's flash
    // attention, which lost most keys at long context, MiMo sometimes skipped
    // it deep into long agent sessions (from about 84K tokens) and still ended
    // its thought with </think>: the thought reached the client as content,
    // and the turn rendered back as <think></think> plus that text, so the
    // next request could not continue from the live cache. With the attention
    // fixed it opened <think> itself at 84K and 121K tokens, so this is a
    // guard: opening it here keeps any thought in reasoning and makes the
    // rendered turn match the generated tokens.
    out.Frame(kThinkOpen);
    if (ThinkingOff(request))
      out.Frame(kThinkClose);
  }
  return out.Take();
}

std::string JoinPieces(const std::vector<PromptPiece>& pieces) {
  std::string text;
  for (const auto& piece : pieces)
    text += piece.text;
  return text;
}

}  // namespace gufo::models::mimo_v26
