#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

#include "config.hpp"

namespace gufo::models::mimo_v26 {

// GPU-free checks that a GGUF is a MiMo-V2.6-Flash text model (ReadConfig):
// architecture `mimo2` with the layout config.cpp checks.
bool ProbeGguf(const core::GgufReader& reader);
bool Probe(std::string_view model_root);
MetadataSource GgufMetadata(const core::GgufReader& reader);

}  // namespace gufo::models::mimo_v26
