#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"

// HIP builds register the provider from gufo_mimo_v26_text (provider.cpp);
// without HIP the probe registers with no execution factory.
void mimo_v26_register(gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "mimo-v26",
      .probe = &gufo::models::mimo_v26::Probe,
      .probe_gguf = &gufo::models::mimo_v26::ProbeGguf,
  });
#else
  (void)registry;
#endif
}
