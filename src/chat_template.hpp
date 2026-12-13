#pragma once

#include <gufo/ext/text.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::mimo_v26 {

// Text of a rendered prompt. `framing` pieces are written by the template and
// may spell special tokens; the rest is client text, tokenized as plain text
// (Tokenizer::EncodePieces).
struct PromptPiece {
  std::string text;
  bool framing{false};
};

// MiMo-V2.6-Flash's chat template (the GGUF's `tokenizer.chat_template`),
// ported by hand; tests/run_template_check.sh compares it with the Jinja.
// Thinking is on unless the request turns it off (`reasoning.enabled` false),
// which ends the prompt with `<think></think>`; with thinking on, the prompt
// ends at `<|im_start|>assistant\n` and the model opens `<think>` itself.
// Each image is kImageMarker in its message's text, at its offset.
std::vector<PromptPiece> RenderChat(const ext::ChatRequest& request,
                                    bool add_generation_prompt = true);
std::string JoinPieces(const std::vector<PromptPiece>& pieces);
bool ThinkingOff(const ext::ChatRequest& request);

// Output contract. Calls use the host's `qwen` dialect (runner ToolFormat()
// kQwen): its scanner reads MiMo's compact spelling, and ToolGrammar() is that
// spelling for ToolGrammarSyntax, so constrained calls match the template's
// render_tool_calls:
//   <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>
// Reasoning uses Gufo's default <think>/</think> tags. InitialOutput is the
// runner's InitialOutputState: the prompt closed reasoning when thinking is
// off; otherwise the model opens <think> itself.
const sampling::JsonConstraint::ToolSyntax& ToolGrammar();
ext::InitialOutputState InitialOutput(const ext::ChatRequest& request);

inline constexpr std::string_view kThinkOpen = "<think>";
inline constexpr std::string_view kThinkClose = "</think>";
inline constexpr std::string_view kImStart = "<|im_start|>";
inline constexpr std::string_view kImEnd = "<|im_end|>";
// The template's image item. The runner replaces the `<|image_pad|>` token
// with the image's embedding rows.
inline constexpr std::string_view kImageMarker =
    "<|vision_start|><|image_pad|><|vision_end|>";
inline constexpr std::string_view kImagePad = "<|image_pad|>";

}  // namespace gufo::models::mimo_v26
