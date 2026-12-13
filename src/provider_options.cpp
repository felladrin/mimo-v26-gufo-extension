#include "provider_options.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include <gufo/ext/gguf_reader.hpp>

#include "engine.hpp"

namespace gufo::models::mimo_v26 {

std::optional<sampling::TextSamplingDefaults> ProbeSamplingDefaults(
    const core::GgufReader& reader) {
  sampling::TextSamplingValues values;
  values.temperature = reader.GetMetadataFloat32("general.sampling.temp");
  values.top_p = reader.GetMetadataFloat32("general.sampling.top_p");
  if (const auto top_k = reader.GetMetadataUint32("general.sampling.top_k"))
    values.top_k = static_cast<std::int32_t>(*top_k);
  if (values == sampling::TextSamplingValues{})
    return std::nullopt;
  return sampling::TextSamplingDefaults{values, values, values};
}

void ApplyProviderOptions(const ext::ParsedOptions& given,
                          engine::Options& options) {
  if (const auto* gib = ext::FindOption<double>(given, "--expert-cache-gib")) {
    if (!std::isfinite(*gib) || *gib < 0 || *gib > 120)
      throw std::invalid_argument("--expert-cache-gib must be within 0-120");
    options.expert_cache_gib = *gib;
  }
  if (const auto* mtp = ext::FindOption<std::int64_t>(given, "--mtp-draft")) {
    if (*mtp != 0 && *mtp != 1)
      throw std::invalid_argument("--mtp-draft must be 0 or 1");
    options.mtp = *mtp == 1;
  }
  if (const auto* path = ext::FindOption<std::string>(given, "--mtp-gguf")) {
    if (path->empty())
      throw std::invalid_argument("--mtp-gguf needs a file");
    options.mtp_path = *path;
  }
  if (const auto* ubatch =
          ext::FindOption<std::int64_t>(given, "--prefill-ubatch")) {
    if (*ubatch < 1 || *ubatch > 32768)
      throw std::invalid_argument("--prefill-ubatch must be within 1-32768");
    options.ubatch = static_cast<int>(*ubatch);
  }
  // an MTP decode step verifies the pending token and the draft in one 2-token pass
  if (options.mtp && options.ubatch < 2)
    throw std::invalid_argument(
        "--prefill-ubatch must be at least 2 with MTP drafting (--mtp-draft 1, the default); "
        "pass --mtp-draft 0 to use 1");
}

}  // namespace gufo::models::mimo_v26
