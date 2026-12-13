#include "vision_encoder.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "vision.hpp"

namespace gufo::models::mimo_v26::vision {
namespace {

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("mmproj: " + message); }

struct GgufDeleter {
  void operator()(gguf_context* g) const { gguf_free(g); }
};

int64_t Key(const gguf_context* g, const char* key, gguf_type type, bool required = true) {
  const int64_t id = gguf_find_key(g, key);
  if (id < 0) {
    if (required) Fail(std::string("missing ") + key);
    return id;
  }
  if (gguf_get_kv_type(g, id) != type) Fail(std::string(key) + " has the wrong type");
  return id;
}

std::uint32_t U32(const gguf_context* g, const char* key) {
  return gguf_get_val_u32(g, Key(g, key, GGUF_TYPE_UINT32));
}

// Checks a weight's shape and type before anything is allocated, so a wrong
// file fails with its tensor's name instead of a ggml assertion in a graph.
void Expect(const ggml_tensor* t, std::initializer_list<int64_t> ne, bool matrix) {
  int d = 0;
  for (const int64_t n : ne) {
    if (t->ne[d] != n)
      Fail(std::string(t->name) + " has dimension " + std::to_string(d) + " = " + std::to_string(t->ne[d]) +
           ", expected " + std::to_string(n));
    ++d;
  }
  for (; d < GGML_MAX_DIMS; ++d)
    if (t->ne[d] != 1) Fail(std::string(t->name) + " has too many dimensions");
  const bool ok = t->type == GGML_TYPE_F32 || (matrix && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16));
  if (!ok) Fail(std::string(t->name) + " has type " + ggml_type_name(t->type) + (matrix ? ", expected F32, F16 or BF16" : ", expected F32"));
}

std::array<float, 3> Triple(const gguf_context* g, const char* key) {
  const int64_t id = gguf_find_key(g, key);
  if (id < 0 || gguf_get_arr_n(g, id) != 3 || gguf_get_arr_type(g, id) != GGUF_TYPE_FLOAT32)
    Fail(std::string("missing or malformed ") + key);
  std::array<float, 3> v{};
  std::memcpy(v.data(), gguf_get_arr_data(g, id), sizeof(v));
  return v;
}

// mimovl.cpp build_mm: matrix products may accumulate in BF16.
ggml_tensor* Mm(ggml_context* c, ggml_tensor* w, ggml_tensor* x) {
  ggml_tensor* cur = ggml_mul_mat(c, w, x);
  (void)ggml_prec_set_acc(cur, GGML_PREC_BF16);
  return cur;
}

// The vision tower's tensors (`v.`) and the projector's (`mm.` except the
// audio tower's `mm.a.`).
bool VisionTensor(const char* name) {
  return std::strncmp(name, "v.", 2) == 0 || (std::strncmp(name, "mm.", 3) == 0 && std::strncmp(name, "mm.a.", 5) != 0);
}

}  // namespace

Encoder::Encoder(const std::string& path, ggml_backend* backend, bool flash_attention)
    : backend_(backend), flash_(flash_attention) {
  if (!backend_) Fail("no backend");
  std::unique_ptr<gguf_context, GgufDeleter> g(gguf_init_from_file(path.c_str(), {true, &meta_}));
  if (!g) Fail("cannot read " + path);
  const int64_t type_id = Key(g.get(), "clip.vision.projector_type", GGUF_TYPE_STRING);
  if (std::string(gguf_get_val_str(g.get(), type_id)) != "mimovl")
    Fail("not a MiMo-VL projector (clip.vision.projector_type must be mimovl)");
  n_embd_ = static_cast<int>(U32(g.get(), "clip.vision.embedding_length"));
  n_head_ = static_cast<int>(U32(g.get(), "clip.vision.attention.head_count"));
  n_head_kv_ = static_cast<int>(U32(g.get(), "clip.vision.attention.head_count_kv"));
  n_layer_ = static_cast<int>(U32(g.get(), "clip.vision.block_count"));
  n_ff_ = static_cast<int>(U32(g.get(), "clip.vision.feed_forward_length"));
  window_ = static_cast<int>(U32(g.get(), "clip.vision.window_size"));
  if (U32(g.get(), "clip.vision.patch_size") != kPatch) Fail("patch size is not 16");
  if (const int64_t id = Key(g.get(), "clip.vision.spatial_merge_size", GGUF_TYPE_UINT32, false);
      id >= 0 && gguf_get_val_u32(g.get(), id) != kMerge)
    Fail("spatial merge size is not 2");
  if (U32(g.get(), "clip.vision.image_min_pixels") != kMinPixels) Fail("image_min_pixels is not 3136");
  if (const int64_t id = Key(g.get(), "clip.use_silu", GGUF_TYPE_BOOL, false); id >= 0 && !gguf_get_val_bool(g.get(), id))
    Fail("the vision MLP is not SiLU-gated");
  if (const int64_t id = Key(g.get(), "clip.vision.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32, false); id >= 0)
    eps_ = gguf_get_val_f32(g.get(), id);
  mean_ = Triple(g.get(), "clip.vision.image_mean");
  std_ = Triple(g.get(), "clip.vision.image_std");
  if (n_embd_ <= 0 || n_layer_ <= 0 || n_ff_ <= 0 || n_head_ <= 0 || n_head_kv_ <= 0 || n_head_ % n_head_kv_ != 0 ||
      window_ <= 0)
    Fail("bad width, depth, head count or window");
  std::vector<int> modes;
  {
    const int64_t id = Key(g.get(), "clip.vision.wa_pattern_mode", GGUF_TYPE_ARRAY);
    if (gguf_get_arr_type(g.get(), id) != GGUF_TYPE_INT32 || static_cast<int>(gguf_get_arr_n(g.get(), id)) != n_layer_)
      Fail("wa_pattern_mode must hold one int32 per layer");
    const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(g.get(), id));
    modes.assign(data, data + n_layer_);
    for (const int m : modes)
      if (m < -1 || m > 1) Fail("wa_pattern_mode values must be -1, 0 or 1");
  }

  // Vision weight tensors in their own context, allocated on the backend,
  // then read from the file.
  const int64_t n = gguf_get_n_tensors(g.get());
  weights_ = ggml_init({static_cast<size_t>(n + 1) * ggml_tensor_overhead(), nullptr, true});
  for (int64_t i = 0; i < n; ++i) {
    const char* name = gguf_get_tensor_name(g.get(), i);
    if (!VisionTensor(name)) continue;
    ggml_tensor* src = ggml_get_tensor(meta_, name);
    ggml_tensor* dst = ggml_dup_tensor(weights_, src);
    ggml_set_name(dst, src->name);
  }
  patch0_ = Get("v.patch_embd.weight");
  patch1_ = Get("v.patch_embd.weight.1");
  post_ln_w_ = Get("v.post_ln.weight");
  post_ln_b_ = ggml_get_tensor(weights_, "v.post_ln.bias");  // optional, as in mtmd
  for (int l = 0; l < n_layer_; ++l) {
    const auto b = "v.blk." + std::to_string(l) + ".";
    layers_.push_back({Get(b + "ln1.weight"), Get(b + "attn_qkv.weight"), Get(b + "attn_qkv.bias"),
                       Get(b + "attn_out.weight"), Get(b + "attn_out.bias"), Get(b + "ln2.weight"),
                       Get(b + "ffn_up.weight"), Get(b + "ffn_up.bias"), Get(b + "ffn_gate.weight"),
                       Get(b + "ffn_gate.bias"), Get(b + "ffn_down.weight"), Get(b + "ffn_down.bias"),
                       modes[l] == -1 ? nullptr : Get(b + "attn_sinks"), modes[l]});
  }
  mm0_w_ = Get("mm.0.weight");
  mm2_w_ = Get("mm.2.weight");
  proj_dim_ = static_cast<int>(mm2_w_->ne[1]);
  // mimovl.cpp derives the head width from the fused QKV rows.
  const int64_t qkv_rows = layers_[0].qkv_w->ne[1];
  head_dim_ = static_cast<int>(qkv_rows / (n_head_ + 2 * n_head_kv_));
  if (static_cast<int64_t>(head_dim_) * (n_head_ + 2 * n_head_kv_) != qkv_rows || head_dim_ % 4 != 0)
    Fail("fused QKV rows do not split into the heads");
  const int64_t E = n_embd_, F = n_ff_, Q = qkv_rows, A = int64_t{n_head_} * head_dim_, k = kPatch,
                M = E * kMerge * kMerge;
  Expect(patch0_, {k, k, 3, E}, true);
  Expect(patch1_, {k, k, 3, E}, true);
  Expect(post_ln_w_, {E}, false);
  if (post_ln_b_) Expect(post_ln_b_, {E}, false);
  for (const Layer& L : layers_) {
    for (ggml_tensor* t : {L.ln1_w, L.ln2_w, L.o_b, L.down_b}) Expect(t, {E}, false);
    Expect(L.qkv_w, {E, Q}, true);
    Expect(L.qkv_b, {Q}, false);
    Expect(L.o_w, {A, E}, true);
    Expect(L.up_w, {E, F}, true);
    Expect(L.gate_w, {E, F}, true);
    Expect(L.up_b, {F}, false);
    Expect(L.gate_b, {F}, false);
    Expect(L.down_w, {F, E}, true);
    if (L.sinks) Expect(L.sinks, {n_head_}, false);
  }
  Expect(mm0_w_, {M, M}, true);
  Expect(mm2_w_, {M, proj_dim_}, true);
  buffer_ = ggml_backend_alloc_ctx_tensors(weights_, backend_);
  if (!buffer_) Fail("cannot allocate the weights on the backend");
  ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  weight_bytes_ = ggml_backend_buffer_get_size(buffer_);
  {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) Fail("cannot open " + path);
    std::vector<char> data;
    const size_t base = gguf_get_data_offset(g.get());
    for (int64_t i = 0; i < n; ++i) {
      const char* name = gguf_get_tensor_name(g.get(), i);
      if (!VisionTensor(name)) continue;
      ggml_tensor* t = ggml_get_tensor(weights_, name);
      data.resize(ggml_nbytes(t));
      if (fseeko(f, static_cast<off_t>(base + gguf_get_tensor_offset(g.get(), i)), SEEK_SET) != 0 ||
          std::fread(data.data(), 1, data.size(), f) != data.size()) {
        std::fclose(f);
        Fail(std::string("short read of ") + t->name);
      }
      ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    std::fclose(f);
  }

  alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
}

Encoder::~Encoder() {
  if (alloc_) ggml_gallocr_free(alloc_);
  if (buffer_) ggml_backend_buffer_free(buffer_);
  if (weights_) ggml_free(weights_);
  if (meta_) ggml_free(meta_);
}

void Encoder::Warmup() {
  const std::uint32_t side = kFactor * 46;  // 46 x 46 = kMaxTokens
  (void)Encode(core::Image{side, side, std::vector<std::uint8_t>(std::size_t{side} * side * 3, 0)});
}

std::size_t Encoder::ComputeBytes() const { return ggml_gallocr_get_buffer_size(alloc_, 0); }

ggml_tensor* Encoder::Get(const std::string& name) const {
  ggml_tensor* t = ggml_get_tensor(weights_, name.c_str());
  if (!t) Fail("missing tensor " + name);
  return t;
}

std::vector<float> Encoder::Encode(const core::Image& pixels) {
  const int nx = static_cast<int>(pixels.width), ny = static_cast<int>(pixels.height);
  if (nx <= 0 || ny <= 0 || nx % kFactor || ny % kFactor) Fail("image size is not a multiple of 32");
  constexpr int merge = kMerge, merge_unit = kMerge * kMerge;
  const int px = nx / kPatch, py = ny / kPatch, n_pos = px * py;
  const int llm_w = px / merge, llm_h = py / merge, n_units = llm_w * llm_h;
  const int E = n_embd_, hd = head_dim_;
  const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int rope_dims = hd / 2;
  int sections[GGML_MROPE_SECTIONS] = {rope_dims / 2, rope_dims / 2, 0, 0};

  constexpr size_t kNodes = 8192;
  ggml_context* c = ggml_init({ggml_tensor_overhead() * kNodes + ggml_graph_overhead_custom(kNodes, false), nullptr, true});
  struct Free {
    ggml_context* c;
    ~Free() { ggml_free(c); }
  } free_ctx{c};
  ggml_cgraph* gf = ggml_new_graph_custom(c, kNodes, false);

  ggml_tensor* inp_raw = ggml_new_tensor_4d(c, GGML_TYPE_F32, nx, ny, 3, 1);
  ggml_set_input(inp_raw);
  ggml_tensor* pos_row = ggml_new_tensor_1d(c, GGML_TYPE_I32, int64_t{n_pos} * 4);
  ggml_set_input(pos_row);
  ggml_tensor* pos_col = ggml_new_tensor_1d(c, GGML_TYPE_I32, int64_t{n_pos} * 4);
  ggml_set_input(pos_col);
  // The column-order permutation of merge units, F32 so that argsort gives
  // its inverse in the graph (as mimovl.cpp).
  ggml_tensor* idx_col_f = ggml_new_tensor_1d(c, GGML_TYPE_F32, n_units);
  ggml_set_input(idx_col_f);
  ggml_tensor* idx_col = ggml_cast(c, idx_col_f, GGML_TYPE_I32);
  ggml_tensor* idx_col_inv = ggml_argsort(c, idx_col_f, GGML_SORT_ORDER_ASC);
  ggml_tensor* mask = ggml_new_tensor_2d(c, flash_ ? GGML_TYPE_F16 : GGML_TYPE_F32, n_pos, n_pos);
  ggml_set_input(mask);

  // Patch embedding: the Conv3d of temporal size 2 on a still image, as two
  // Conv2d over the same frame; patches in 2x2 merge-unit order.
  ggml_tensor* x = ggml_add(c, ggml_conv_2d(c, patch0_, inp_raw, kPatch, kPatch, 0, 0, 1, 1),
                            ggml_conv_2d(c, patch1_, inp_raw, kPatch, kPatch, 0, 0, 1, 1));
  x = ggml_permute(c, x, 1, 2, 0, 3);
  x = ggml_cont_4d(c, x, E * merge, px / merge, py, 1);
  x = ggml_reshape_4d(c, x, E * merge, px / merge, merge, py / merge);
  x = ggml_permute(c, x, 0, 2, 1, 3);
  x = ggml_cont_3d(c, x, E, n_pos, 1);

  // Permutes whole merge units, keeping each unit's patch order.
  const auto reorder = [&](ggml_tensor* t, ggml_tensor* idx) {
    ggml_tensor* y = ggml_get_rows(c, ggml_reshape_2d(c, t, int64_t{E} * merge_unit, n_units), idx);
    return ggml_reshape_3d(c, y, E, n_pos, 1);
  };

  int prev_mode = -1;
  for (const Layer& L : layers_) {
    const bool full = L.mode == -1, col = L.mode == 1;
    if (col && prev_mode != 1)
      x = reorder(x, idx_col);
    else if (!col && prev_mode == 1)
      x = reorder(x, idx_col_inv);

    ggml_tensor* cur = ggml_mul(c, ggml_rms_norm(c, x, eps_), L.ln1_w);
    ggml_tensor* qkv = ggml_add(c, Mm(c, L.qkv_w, cur), L.qkv_b);
    const size_t row = ggml_row_size(qkv->type, hd);
    ggml_tensor* q = ggml_view_3d(c, qkv, hd, n_head_, n_pos, row, qkv->nb[1], 0);
    ggml_tensor* k = ggml_view_3d(c, qkv, hd, n_head_kv_, n_pos, row, qkv->nb[1],
                                  ggml_row_size(qkv->type, int64_t{n_head_} * hd));
    ggml_tensor* v = ggml_view_3d(c, qkv, hd, n_head_kv_, n_pos, row, qkv->nb[1],
                                  ggml_row_size(qkv->type, int64_t{n_head_ + n_head_kv_} * hd));
    ggml_tensor* pos = col ? pos_col : pos_row;
    q = ggml_rope_multi(c, q, pos, nullptr, rope_dims, sections, GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1.0f, 0.0f,
                        1.0f, 32.0f, 1.0f);
    k = ggml_rope_multi(c, k, pos, nullptr, rope_dims, sections, GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1.0f, 0.0f,
                        1.0f, 32.0f, 1.0f);

    // mtmd_graph::build_attn: windowed layers take the banded mask and sinks.
    ggml_tensor* kq_mask = full ? nullptr : mask;
    ggml_build_forward_order(gf, q);
    ggml_build_forward_order(gf, k);
    ggml_build_forward_order(gf, v);
    q = ggml_permute(c, q, 0, 2, 1, 3);
    k = ggml_permute(c, k, 0, 2, 1, 3);
    if (flash_) {
      v = ggml_permute(c, v, 0, 2, 1, 3);
      k = ggml_cast(c, k, GGML_TYPE_F16);
      v = ggml_cast(c, v, GGML_TYPE_F16);
      cur = ggml_flash_attn_ext(c, q, k, v, kq_mask, kq_scale, 0.0f, 0.0f);
      (void)ggml_prec_set_acc(cur, GGML_PREC_F32);
      if (L.sinks) ggml_flash_attn_ext_set_sinks(cur, L.sinks);
      cur = ggml_reshape_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    } else {
      v = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
      ggml_tensor* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k, q), kq_mask, kq_scale, 0.0f);
      if (L.sinks) ggml_soft_max_add_sinks(kq, L.sinks);
      cur = ggml_permute(c, ggml_mul_mat(c, v, kq), 0, 2, 1, 3);
      cur = ggml_cont_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    }
    cur = ggml_add(c, Mm(c, L.o_w, cur), L.o_b);
    x = ggml_add(c, cur, x);

    cur = ggml_mul(c, ggml_rms_norm(c, x, eps_), L.ln2_w);
    ggml_tensor* up = ggml_add(c, Mm(c, L.up_w, cur), L.up_b);
    ggml_tensor* gate = ggml_add(c, Mm(c, L.gate_w, cur), L.gate_b);
    cur = ggml_add(c, Mm(c, L.down_w, ggml_swiglu_split(c, gate, up)), L.down_b);
    x = ggml_add(c, x, cur);
    prev_mode = L.mode;
  }
  if (prev_mode == 1) x = reorder(x, idx_col_inv);

  // Merger: LayerNorm, then a GELU MLP over each merge unit's four patches.
  x = ggml_mul(c, ggml_norm(c, x, 1e-6f), post_ln_w_);
  if (post_ln_b_) x = ggml_add(c, x, post_ln_b_);
  ggml_tensor* e = ggml_reshape_3d(c, x, int64_t{E} * merge_unit, n_units, 1);
  e = Mm(c, mm2_w_, ggml_gelu(c, Mm(c, mm0_w_, e)));
  ggml_set_output(e);
  ggml_build_forward_expand(gf, e);

  if (!ggml_gallocr_alloc_graph(alloc_, gf)) Fail("cannot allocate the encoder graph");
  const std::vector<float> planar = Normalize(pixels, mean_, std_);
  ggml_backend_tensor_set(inp_raw, planar.data(), 0, planar.size() * sizeof(float));

  // mtmd-subcontext.cpp (PROJECTOR_TYPE_MIMOVL): (h, w) of each patch in
  // merge-unit raster order; the column layers take the same positions with
  // the units in column order. ggml_rope_multi's vision mode reads h from the
  // first quarter and w from the second.
  std::vector<int32_t> h_row(n_pos), w_row(n_pos);
  for (int ty = 0, i = 0; ty < llm_h; ++ty)
    for (int tx = 0; tx < llm_w; ++tx)
      for (int dy = 0; dy < merge; ++dy)
        for (int dx = 0; dx < merge; ++dx, ++i) {
          h_row[i] = ty * merge + dy;
          w_row[i] = tx * merge + dx;
        }
  std::vector<float> idx(n_units);
  for (int r = 0; r < llm_h; ++r)
    for (int col = 0; col < llm_w; ++col) idx[col * llm_h + r] = static_cast<float>(r * llm_w + col);
  std::vector<int32_t> prow(std::size_t{4} * n_pos, 0), pcol(std::size_t{4} * n_pos, 0);
  for (int u = 0; u < n_units; ++u)
    for (int kk = 0; kk < merge_unit; ++kk) {
      const int dst = u * merge_unit + kk, src = static_cast<int>(idx[u]) * merge_unit + kk;
      prow[dst] = h_row[dst];
      prow[n_pos + dst] = w_row[dst];
      pcol[dst] = h_row[src];
      pcol[n_pos + dst] = w_row[src];
    }
  // An input no layer reads (no column layers, no windowed layers) is not
  // in the graph and has no buffer.
  const auto set = [](ggml_tensor* t, const void* data, std::size_t bytes) {
    if (t->buffer) ggml_backend_tensor_set(t, data, 0, bytes);
  };
  set(pos_row, prow.data(), prow.size() * sizeof(int32_t));
  set(pos_col, pcol.data(), pcol.size() * sizeof(int32_t));
  set(idx_col_f, idx.data(), idx.size() * sizeof(float));
  // Banded window: |q - k| <= window attends.
  std::vector<float> band(static_cast<std::size_t>(n_pos) * n_pos, std::numeric_limits<float>::lowest());
  for (int qi = 0; qi < n_pos; ++qi)
    for (int ki = std::max(0, qi - window_); ki <= std::min(n_pos - 1, qi + window_); ++ki)
      band[static_cast<std::size_t>(qi) * n_pos + ki] = 0.0f;
  if (flash_) {
    std::vector<ggml_fp16_t> half(band.size());
    ggml_fp32_to_fp16_row(band.data(), half.data(), static_cast<int64_t>(band.size()));
    set(mask, half.data(), half.size() * sizeof(ggml_fp16_t));
  } else {
    set(mask, band.data(), band.size() * sizeof(float));
  }
  if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) Fail("encoder graph failed");
  std::vector<float> rows(ggml_nelements(e));
  ggml_backend_tensor_get(e, rows.data(), 0, rows.size() * sizeof(float));
  return rows;
}

}  // namespace gufo::models::mimo_v26::vision
