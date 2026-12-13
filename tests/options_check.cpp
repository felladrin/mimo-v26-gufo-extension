// CPU check of the provider options (src/provider_options.cpp, compiled in): ranges and combinations the engine
// can't run are refused at parse time. GgufReader's two metadata getters are stubbed; nothing reads a file.
// Usage: options_check   (built by run_options_check.sh)
#include "../src/provider_options.cpp"

#include <cstdio>

namespace gufo::core {
std::optional<std::uint32_t> GgufReader::GetMetadataUint32(std::string_view) const noexcept { return std::nullopt; }
std::optional<float> GgufReader::GetMetadataFloat32(std::string_view) const noexcept { return std::nullopt; }
}  // namespace gufo::core

namespace m = gufo::models::mimo_v26;

int main() {
  struct Case {
    const char* what;
    gufo::ext::ParsedOptions given;
    bool ok;
  };
  const Case cases[] = {
      {"defaults", {}, true},
      {"--prefill-ubatch 2", {{"--prefill-ubatch", std::int64_t{2}}}, true},
      {"--prefill-ubatch 1 with MTP (the default)", {{"--prefill-ubatch", std::int64_t{1}}}, false},
      {"--prefill-ubatch 1 --mtp-draft 1", {{"--prefill-ubatch", std::int64_t{1}}, {"--mtp-draft", std::int64_t{1}}},
       false},
      {"--prefill-ubatch 1 --mtp-draft 0", {{"--prefill-ubatch", std::int64_t{1}}, {"--mtp-draft", std::int64_t{0}}},
       true},
      {"--prefill-ubatch 0", {{"--prefill-ubatch", std::int64_t{0}}, {"--mtp-draft", std::int64_t{0}}}, false},
      {"--mtp-draft 2", {{"--mtp-draft", std::int64_t{2}}}, false},
      {"--expert-cache-gib -1", {{"--expert-cache-gib", -1.0}}, false},
  };
  int fail = 0;
  for (const auto& c : cases) {
    m::engine::Options o;
    std::string error;
    bool ok = true;
    try {
      m::ApplyProviderOptions(c.given, o);
    } catch (const std::invalid_argument& e) {
      ok = false;
      error = e.what();
    }
    std::printf("%s: %s %s%s%s\n", ok == c.ok ? "PASS" : "FAIL", ok ? "accepts" : "refuses", c.what,
                error.empty() ? "" : ": ", error.c_str());
    fail |= ok != c.ok;
  }
  return fail;
}
