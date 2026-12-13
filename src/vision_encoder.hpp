#pragma once

#include <array>
#include <cstddef>
#include <gufo/ext/image.hpp>
#include <string>
#include <vector>

struct ggml_backend;
struct ggml_context;
struct ggml_tensor;
struct ggml_backend_buffer;
struct ggml_gallocr;

namespace gufo::models::mimo_v26::vision {

// MiMo-V2.6-Flash's vision encoder and projector, from an mmproj GGUF with
// `clip.projector_type = mimovl` (mmproj-MiMo-V2.6-Flash-MOPD-BF16.gguf), as
// llama.cpp's tools/mtmd/models/mimovl.cpp builds it: a 28-layer
// Qwen2.5-VL-shaped ViT over 16x16 patches in 2x2 merge order, with GQA
// (32 query, 8 key/value heads of 64), 2D rotary positions, full layers and
// banded windowed layers with attention sinks (row or column order per
// layer), RMSNorm and SwiGLU with biases, then a LayerNorm and a GELU MLP
// over each 2x2 merge unit into the language model's width.
class Encoder {
public:
  // Loads the vision tensors onto `backend` (not owned); the audio tower in
  // the same file is skipped. Throws std::runtime_error.
  // `flash_attention`: ggml_flash_attn_ext with F16 keys, values and mask, as
  // mtmd does when flash attention is on; otherwise F32 scores and softmax
  // (the full layers then hold heads x patches^2 F32 scores).
  Encoder(const std::string& path, ggml_backend* backend, bool flash_attention);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  // Rows of the image tokens, [grid tokens][Dim()] F32, in merge-unit raster
  // order. `pixels` must already be resized to a vision::Grid.
  [[nodiscard]] std::vector<float> Encode(const core::Image& pixels);

  // Encodes a 1472x1472 image (kMaxTokens, the most patches), so the compute
  // buffer is allocated at load and ComputeBytes() is its final size.
  void Warmup();

  [[nodiscard]] int Dim() const noexcept { return proj_dim_; }
  [[nodiscard]] std::size_t WeightBytes() const noexcept { return weight_bytes_; }
  [[nodiscard]] std::size_t ComputeBytes() const;

private:
  struct Layer {
    ggml_tensor *ln1_w, *qkv_w, *qkv_b, *o_w, *o_b, *ln2_w;
    ggml_tensor *up_w, *up_b, *gate_w, *gate_b, *down_w, *down_b;
    ggml_tensor* sinks;  // windowed layers only
    int mode;            // -1 full, 0 row windows, 1 column windows
  };
  ggml_tensor* Get(const std::string& name) const;

  ggml_backend* backend_;
  bool flash_;
  ggml_context* meta_ = nullptr;     // gguf tensor metadata
  ggml_context* weights_ = nullptr;  // vision weight tensors on the backend
  ggml_backend_buffer* buffer_ = nullptr;
  ggml_gallocr* alloc_ = nullptr;
  std::size_t weight_bytes_ = 0;
  int n_embd_ = 0, n_head_ = 0, n_head_kv_ = 0, head_dim_ = 0, n_layer_ = 0, n_ff_ = 0, proj_dim_ = 0;
  int window_ = 0;
  float eps_ = 1e-6f;
  std::array<float, 3> mean_{}, std_{};
  ggml_tensor *patch0_ = nullptr, *patch1_ = nullptr, *post_ln_w_ = nullptr, *post_ln_b_ = nullptr;
  ggml_tensor *mm0_w_ = nullptr, *mm2_w_ = nullptr;
  std::vector<Layer> layers_;
};

}  // namespace gufo::models::mimo_v26::vision
