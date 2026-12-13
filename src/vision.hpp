#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/image.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Image input for MiMo-V2.6-Flash: the preprocessing of llama.cpp's mtmd for
// the `mimovl` projector (tools/mtmd at 1f48d0c2df, MIT) and the prompt spans.
namespace gufo::models::mimo_v26::vision {

inline constexpr std::uint32_t kPatch = 16;
inline constexpr std::uint32_t kMerge = 2;
inline constexpr std::uint32_t kFactor = kPatch * kMerge;  // pixels per image token side
// clip.vision.image_min_pixels of the mmproj (the Encoder checks it).
inline constexpr std::uint32_t kMinPixels = 3136;
// mtmd-model.cpp: set_default_max_tokens(46*46) caps the mmproj's
// image_max_pixels (12845056) at 2116 tokens unless --image-max-tokens is set;
// the llama.cpp server this extension replaces runs with that default.
inline constexpr std::uint32_t kMaxTokens = 46 * 46;
// ImageDetail::kLow: OpenAI's 512-pixel low detail on the 32-pixel grid (16 x 16 tokens).
inline constexpr std::uint32_t kLowDetailMaxTokens = 256;
// The fewest rows PlanGrid gives an image: kMinPixels / 1024 rounds up to 4
// (tests/vision_plan_check.cpp checks it over many sizes).
inline constexpr std::uint32_t kMinImageRows = 4;

// Token ids (control tokens of the GGUF vocabulary). The chat template writes
// <|vision_start|><|image_pad|><|vision_end|> per image; each <|image_pad|>
// becomes the image's rows, as llama.cpp's mtmd places them between the two
// delimiters.
inline constexpr std::int32_t kVisionStartToken = 151652;  // <|vision_start|>
inline constexpr std::int32_t kVisionEndToken = 151653;    // <|vision_end|>
inline constexpr std::int32_t kImagePadToken = 151655;     // <|image_pad|>

// Bumped whenever preprocessing changes what an image encodes to; part of the
// cache identity of every image.
inline constexpr std::string_view kPreprocessingVersion = "mimo-v26-smart-resize32-half-even-pil-bicubic-clip-v1";

// The size an image is resized to: aspect kept, both sides multiples of 32,
// at least kMinPixels and at most `max_tokens` image tokens (mtmd's
// calc_size_preserved_ratio with the dyn_size preprocessor's options).
struct Grid {
  std::uint32_t width{0};
  std::uint32_t height{0};
  [[nodiscard]] std::uint32_t Tokens() const noexcept { return (width / kFactor) * (height / kFactor); }
  bool operator==(const Grid&) const = default;
};
[[nodiscard]] Grid PlanGrid(std::uint32_t width, std::uint32_t height, std::uint32_t max_tokens = kMaxTokens);

// Throws std::invalid_argument when `images` images cannot fit `max_context`
// next to `text_tokens` other tokens even at their smallest (kMinImageRows
// each). Runs before any image is decoded, so a request cannot make the
// server decode and keep more images than the context could ever hold.
void CheckImageBudget(std::size_t text_tokens, std::size_t images, std::size_t max_context);

// Pillow's bicubic resampling (a = -0.5, 22-bit fixed point), as mtmd's
// resize_pillow; a same-size request returns a copy.
[[nodiscard]] core::Image ResizeBicubic(const core::Image& image, std::uint32_t width, std::uint32_t height);

// RGB8 to planar float [3][height][width], (x / 255 - mean) / std per channel.
[[nodiscard]] std::vector<float> Normalize(const core::Image& image, const std::array<float, 3>& mean,
                                           const std::array<float, 3>& std);

// One image of a prompt: its resized pixels and where its rows go.
struct PreparedImage {
  std::shared_ptr<const core::Image> pixels;  // resized to grid
  Grid grid;
  std::uint32_t offset{0};  // position of the first image row (after <|vision_start|>)
  // Covers this image and every earlier one: pixels, placement,
  // preprocessing version and encoder identity.
  std::array<std::uint8_t, 32> prefix_identity{};
};

struct Prompt {
  std::vector<std::int32_t> tokens;
  std::vector<PreparedImage> images;
  std::vector<std::uint8_t> cache_identity;  // of all images
  // Identity of the images whose rows start before `token_count`; empty when none.
  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(std::size_t token_count) const;
};

struct ImageInput {
  std::shared_ptr<const std::vector<std::uint8_t>> bytes;
  bool low_detail{false};  // at most kLowDetailMaxTokens tokens
};

// "mimo-v26-mmproj-sha256:" and the file's SHA-256: part of every image's
// cache identity. Throws std::runtime_error.
[[nodiscard]] std::string MmprojIdentity(const std::string& path);

// Replaces each kImagePadToken of the rendered prompt, in order, with the
// matching image's rows (kImagePadToken placeholders; the image is decoded
// and resized here). The number of placeholders must equal the number of
// images. CheckImageBudget runs first with `image_budget` as the context.
// Throws std::invalid_argument for undecodable images or a prompt over
// `max_context`. `size_only` keeps no pixels and computes no identity: only
// `tokens` is meaningful.
[[nodiscard]] Prompt Expand(std::span<const std::int32_t> rendered, std::span<const ImageInput> images,
                            std::string_view encoder_identity, std::size_t max_context, std::size_t image_budget,
                            bool size_only = false);

}  // namespace gufo::models::mimo_v26::vision
