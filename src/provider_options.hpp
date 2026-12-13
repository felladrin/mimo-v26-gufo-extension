#pragma once

#include <gufo/ext/options.hpp>
#include <gufo/ext/text.hpp>
#include <optional>
#include <string_view>

namespace gufo::core {
class GgufReader;
}  // namespace gufo::core

namespace gufo::models::mimo_v26 {

namespace engine {
struct Options;
}  // namespace engine

inline constexpr std::string_view kModelId = "MiMo-V2.6-Flash";
inline constexpr std::string_view kStateAbi = "mimo-v26-kv-v1";
// Positions per session when --context is not given, as the llama.cpp entry
// this replaces: full-attention rows take 23,040 bytes per position (1.41 GiB
// at 65,536); sliding-window layers keep 128 positions whatever the context.
inline constexpr int kDefaultContext = 65536;

// The sampling the GGUF recommends (general.sampling.temp, top_p, top_k), for
// every thinking mode. Missing keys stay neutral.
std::optional<sampling::TextSamplingDefaults> ProbeSamplingDefaults(
    const core::GgufReader& reader);

// --expert-cache-gib, --prefill-ubatch, --mtp-draft and --mtp-gguf; throws std::invalid_argument.
void ApplyProviderOptions(const ext::ParsedOptions& given,
                          engine::Options& options);

}  // namespace gufo::models::mimo_v26
