#pragma once

// Test-only stand-in for gufo::json::parse, whose real implementation is Gufo's
// Rust parser (not linkable in CPU checks). Like it, a number keeps the token
// it was read from (Value::Numbers::kAsParsed). Include in one translation unit.
#include <gufo/ext/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gufo::json {
namespace detail {
struct Parser {
  std::string_view s;
  std::size_t i = 0;
  [[noreturn]] void Fail(const char* what) {
    throw std::runtime_error(std::string("json stub: ") + what + " at " + std::to_string(i));
  }
  void Ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i; }
  static void Utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) out += char(cp);
    else if (cp < 0x800) { out += char(0xC0 | cp >> 6); out += char(0x80 | (cp & 63)); }
    else if (cp < 0x10000) { out += char(0xE0 | cp >> 12); out += char(0x80 | (cp >> 6 & 63)); out += char(0x80 | (cp & 63)); }
    else { out += char(0xF0 | cp >> 18); out += char(0x80 | (cp >> 12 & 63)); out += char(0x80 | (cp >> 6 & 63)); out += char(0x80 | (cp & 63)); }
  }
  unsigned Hex4() {
    if (i + 4 > s.size()) Fail("short \\u");
    unsigned v = std::stoul(std::string(s.substr(i, 4)), nullptr, 16);
    i += 4;
    return v;
  }
  std::string String() {
    if (s[i] != '"') Fail("expected string");
    ++i;
    std::string out;
    while (true) {
      if (i >= s.size()) Fail("unterminated string");
      const char c = s[i++];
      if (c == '"') return out;
      if (c != '\\') { out += c; continue; }
      const char e = s[i++];
      switch (e) {
        case 'n': out += '\n'; break; case 't': out += '\t'; break; case 'r': out += '\r'; break;
        case 'b': out += '\b'; break; case 'f': out += '\f'; break;
        case 'u': {
          unsigned cp = Hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && s.substr(i, 2) == "\\u") { i += 2; cp = 0x10000 + ((cp - 0xD800) << 10) + (Hex4() - 0xDC00); }
          Utf8(out, cp);
          break;
        }
        default: out += e;
      }
    }
  }
  Value Parse() {
    Ws();
    if (i >= s.size()) Fail("unexpected end");
    Value v;
    const char c = s[i];
    if (c == '{') {
      v = Value::object(); ++i; Ws();
      if (s[i] == '}') { ++i; return v; }
      while (true) {
        Ws(); std::string key = String(); Ws();
        if (s[i++] != ':') Fail("expected :");
        v.obj_.emplace_back(std::move(key), Parse()); Ws();
        if (s[i] == ',') { ++i; continue; }
        if (s[i++] != '}') Fail("expected }");
        return v;
      }
    }
    if (c == '[') {
      v = Value::array(); ++i; Ws();
      if (s[i] == ']') { ++i; return v; }
      while (true) {
        v.arr_.push_back(Parse()); Ws();
        if (s[i] == ',') { ++i; continue; }
        if (s[i++] != ']') Fail("expected ]");
        return v;
      }
    }
    if (c == '"') return Value(String());
    if (s.substr(i, 4) == "true") { i += 4; return Value(true); }
    if (s.substr(i, 5) == "false") { i += 5; return Value(false); }
    if (s.substr(i, 4) == "null") { i += 4; return Value(nullptr); }
    const std::size_t start = i;
    while (i < s.size() && std::string_view("+-0123456789.eE").find(s[i]) != std::string_view::npos) ++i;
    if (start == i) Fail("unexpected character");
    v.type_ = Value::Type::kNumber;
    v.str_ = std::string(s.substr(start, i - start));
    v.num_ = std::stod(v.str_);
    return v;
  }
};
}  // namespace detail

Value parse(std::string_view text) {
  detail::Parser p{text};
  Value v = p.Parse();
  p.Ws();
  if (p.i != text.size()) p.Fail("trailing data");
  return v;
}
}  // namespace gufo::json
