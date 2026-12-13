#pragma once

// MetadataSource over ggml's GGUF reader: the engine and the CPU tests read
// the first shard's metadata and the tensors of every shard with it.
#include <cstring>
#include <functional>

#include "config.hpp"
#include "gguf.h"

namespace gufo::models::mimo_v26 {

inline MetadataSource GgmlMetadata(
    const gguf_context* g,
    std::function<std::vector<std::uint64_t>(std::string_view)> tensor) {
  const auto key = [g](std::string_view k, gguf_type type) -> int64_t {
    const int64_t id = gguf_find_key(g, std::string(k).c_str());
    return id >= 0 && gguf_get_kv_type(g, id) == type ? id : -1;
  };
  MetadataSource m;
  m.string = [key, g](std::string_view k) -> std::optional<std::string> {
    const auto id = key(k, GGUF_TYPE_STRING);
    if (id < 0)
      return std::nullopt;
    return std::string(gguf_get_val_str(g, id));
  };
  m.u32 = [key, g](std::string_view k) -> std::optional<std::uint32_t> {
    const auto id = key(k, GGUF_TYPE_UINT32);
    if (id < 0)
      return std::nullopt;
    return gguf_get_val_u32(g, id);
  };
  m.f32 = [key, g](std::string_view k) -> std::optional<float> {
    const auto id = key(k, GGUF_TYPE_FLOAT32);
    if (id < 0)
      return std::nullopt;
    return gguf_get_val_f32(g, id);
  };
  m.ints = [key, g](std::string_view k) {
    std::vector<std::int64_t> out;
    const auto id = key(k, GGUF_TYPE_ARRAY);
    if (id < 0)
      return out;
    const auto t = gguf_get_arr_type(g, id);
    const auto n = gguf_get_arr_n(g, id);
    const void* d = gguf_get_arr_data(g, id);
    for (size_t i = 0; i < n; ++i) {
      if (t == GGUF_TYPE_INT32)
        out.push_back(static_cast<const std::int32_t*>(d)[i]);
      else if (t == GGUF_TYPE_UINT32)
        out.push_back(static_cast<const std::uint32_t*>(d)[i]);
      else
        return std::vector<std::int64_t>{};
    }
    return out;
  };
  m.tensor = std::move(tensor);
  return m;
}

}  // namespace gufo::models::mimo_v26
