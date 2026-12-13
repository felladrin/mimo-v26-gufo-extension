#pragma once

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::mimo_v26 {

// `TextProvider::create`: loads the engine and serves component-cache sessions.
std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::mimo_v26
