// Cross-check of the chat-template references with llama.cpp's own path, the
// renderer the llama.cpp server this extension replaces uses: the cases go
// through common_chat_msgs_parse_oaicompat / common_chat_tools_parse_oaicompat
// and common_chat_templates_apply (llama.cpp's Jinja engine). Cases with
// images are skipped (the server swaps image parts for its media marker before
// templating). Built against a CPU-only llama.cpp by run_template_llama_check.sh.
//
// Usage: render_template_llama TEMPLATE.jinja CASES.json > OUT   (same format as render_template.py)
#include <fstream>
#include <iostream>
#include <sstream>

#include "chat.h"

static std::string Read(const char* path) {
  std::ifstream f(path, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static bool HasImage(const common_json& messages) {
  for (size_t i = 0; i < messages.size(); ++i) {
    const auto& content = messages[i].value("content", common_json());
    if (!content.is_array()) continue;
    for (size_t j = 0; j < content.size(); ++j)
      if (content[j].contains("image_url")) return true;
  }
  return false;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: render_template_llama TEMPLATE CASES\n";
    return 2;
  }
  auto templates = common_chat_templates_init(nullptr, Read(argv[1]));
  const auto cases = common_json::parse(Read(argv[2]));
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& c = cases[i];
    if (HasImage(c["messages"])) continue;
    common_chat_templates_inputs inputs;
    inputs.messages = common_chat_msgs_parse_oaicompat(c["messages"]);
    if (c.contains("tools")) inputs.tools = common_chat_tools_parse_oaicompat(c["tools"]);
    inputs.add_generation_prompt = c.value("add_generation_prompt", true);
    inputs.enable_thinking = c.value("enable_thinking", true);
    inputs.use_jinja = true;
    const auto params = common_chat_templates_apply(templates.get(), inputs);
    std::cout << "### " << c["name"].get<std::string>() << "\n" << params.prompt.str() << "\n### END\n";
  }
  return 0;
}
