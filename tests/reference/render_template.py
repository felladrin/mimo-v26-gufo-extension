"""Independent reference for the chat template: the GGUF's Jinja rendered with
jinja2 the way Hugging Face transformers renders chat templates (sandboxed,
trim_blocks, lstrip_blocks, its tojson filter), after llama.cpp's request
workaround that maps the developer role to system (common/chat.cpp).

Usage: python render_template.py TEMPLATE.jinja CASES.json > OUT
OUT: "### NAME" lines, each followed by the rendered prompt and "### END".
Run with: uv run --no-project --with jinja2==3.1.6 python ...
"""
import json
import sys

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # transformers.utils.chat_template_utils._compile_jinja_template
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def main():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    template = env.from_string(open(sys.argv[1], encoding="utf-8").read())
    cases = json.load(open(sys.argv[2], encoding="utf-8"))
    out = sys.stdout
    for case in cases:
        messages = [dict(m, role="system") if m["role"] == "developer" else m for m in case["messages"]]
        kwargs = {"messages": messages, "add_generation_prompt": case.get("add_generation_prompt", True)}
        if "tools" in case:
            kwargs["tools"] = case["tools"]
        if "enable_thinking" in case:
            kwargs["enable_thinking"] = case["enable_thinking"]
        out.write("### " + case["name"] + "\n" + template.render(**kwargs) + "\n### END\n")


if __name__ == "__main__":
    main()
