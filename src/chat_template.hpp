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
