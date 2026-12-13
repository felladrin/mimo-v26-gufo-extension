#include <gufo/ext/generated/mimo_v26_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "provider_options.hpp"
#include "runner.hpp"

void mimo_v26_provider_register(gufo::ext::Registry& registry) {
  namespace mm = gufo::models::mimo_v26;
  registry.AddProvider(gufo::ext::generated::extension_mimo_v26::kProvider_mimo_v26);
  registry.AddTextProvider({
      .id = "mimo-v26",
      .probe = &mm::Probe,
      .probe_gguf = &mm::ProbeGguf,
      .create = &mm::CreateRunner,
      .sampling_defaults = &mm::ProbeSamplingDefaults,
      // Expert types core may not size (IQ1_M, IQ2_XS, ...); the engine reads them with ggml.
      .accepts_unsized_tensors = true,
  });
}
