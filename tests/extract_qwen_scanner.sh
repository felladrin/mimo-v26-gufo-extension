#!/bin/sh
# Writes the host's Qwen tool-call scanner (Gufo GUFO_REF, default v0.41.0: QwenToolSyntax, the scan structs
# and ScanQwenToolCall from src/families/qwen/text/chat_template.*) to OUT, so qwen_scan_check tests MiMo's
# compact calls against the parser the server runs. Usage: extract_qwen_scanner.sh GUFO_SRC OUT [GUFO_REF]
set -e
G=$1; OUT=$2; REF=${3:-v0.41.0}
{
  echo "// Extracted from Gufo $REF by tests/extract_qwen_scanner.sh (MIT, see Gufo's LICENSE)."
  echo "#include <cctype>"; echo "#include <optional>"; echo "#include <string>"; echo "#include <string_view>"; echo "#include <vector>"
  echo "namespace host_qwen {"
  git -C "$G" show "$REF:src/families/qwen/text/chat_template.hpp" | \
    awk '/^struct QwenToolSyntax/{on=1} on{print} /^\[\[nodiscard\]\] QwenToolCallScan ScanQwenToolCall/{exit}'
  echo "namespace {"
  git -C "$G" show "$REF:src/families/qwen/text/chat_template.cpp" | \
    awk '/^\/\/ The API surface trims framing/{on=1} on && /^}  \/\/ namespace$/{exit} on{print}'
  echo "}  // namespace"
  git -C "$G" show "$REF:src/families/qwen/text/chat_template.cpp" | \
    awk '/^QwenToolCallScan ScanQwenToolCall/{on=1} on{print} on && /^}$/{exit}'
  echo "}  // namespace host_qwen"
} > "$OUT"
