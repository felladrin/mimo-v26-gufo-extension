#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "engine.hpp"
#include "probe.hpp"
#include "provider_options.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"
#include "vision_encoder.hpp"

namespace gufo::models::mimo_v26 {
namespace {

using cache::Rows;
using cache::TransferResult;

void Check(hipError_t result) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string("mimo-v26: ") + hipGetErrorString(result));
}

void Log(std::string_view message) {
  std::fprintf(stderr, "mimo-v26: %.*s\n", static_cast<int>(message.size()), message.data());
}

// Component 1: every full-attention layer's key and value rows of a position
// (append rows). Component 2: the sliding-window rings, which hold the last
// 128 positions and so are a private state of the frontier. Component 3: the
// frontier's logits.
constexpr Rows kChunkRows = 256;
constexpr cache::ComponentId kRowsId{1};
constexpr cache::ComponentId kRingId{2};
constexpr cache::ComponentId kLogitsId{3};
// Pinned RAM-cache backing, as DeepSeek's adapter plans it: payloads take
// whole 64 KiB pages with per-page metadata, and a tenth of the budget beyond
// a fixed reserve is left to the cache's other memory.
constexpr std::size_t kBackingPage = 65536, kBackingBlockMetadata = 1024,
                      kBackingHeader = 4096, kBackingReserve = 4ULL << 20;
constexpr std::size_t kBatchTransferStreams = 16;
// The automatic RAM prompt cache: at most this much pinned host memory.
constexpr std::size_t kRamCacheCapBytes = std::size_t{8} << 30;

using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;
bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier)
      return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}

// Where one full-attention layer part's rows sit inside a position row.
struct RowPart {
  int layer, part;
  std::size_t offset, bytes;
};
std::vector<RowPart> RowLayout() {
  std::vector<RowPart> parts;
  std::size_t offset = 0;
  for (int l = 0; l < engine::GetInfo().layers; ++l) {
    if (engine::LayerIsSliding(l))
      continue;
    for (int p = 0; p < 2; ++p) {
      parts.push_back({l, p, offset, engine::RowBytes(l, p)});
      offset += engine::RowBytes(l, p);
    }
  }
  return parts;
}
// The rings' private state: every sliding-window layer's key then value ring.
struct RingPart {
  int layer, part;
  std::size_t offset, bytes;
};
std::vector<RingPart> RingLayout(engine::Session* session) {
  std::vector<RingPart> parts;
  std::size_t offset = 0;
  for (int l = 0; l < engine::GetInfo().layers; ++l) {
    if (!engine::LayerIsSliding(l))
      continue;
    for (int p = 0; p < 2; ++p) {
      std::size_t bytes = 0;
      (void)engine::Rows(session, l, p, &bytes);
      parts.push_back({l, p, offset, bytes});
      offset += bytes;
    }
  }
  return parts;
}

class Adapter;

class Slot final : public cache::Slot {
public:
  Slot(Adapter& adapter, cache::MutationGuard& guard)
      : adapter(adapter), guard(guard), session(engine::CreateSession()) {}
  ~Slot() override;
  bool IsValid() const noexcept override { return !restoring && !failed; }

  struct Job {
    Slot* owner;
    bool load;
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;
    bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result || completion->Ready();
    }
    TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed)
          owner->failed = true;
        --owner->pending;
      }
      return *result;
    }
  };
  class Signal final : public cache::CompletionSignal {
  public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }

  private:
    std::shared_ptr<Job> job_;
  };

  // Runs before an evaluation writes positions [first, end).
  void BeforeWrite(Rows first, Rows end) {
    if (restoring || failed || pending)
      throw std::logic_error("MiMo slot is not ready for mutation");
    if (first < end)
      guard.BeforeOverwrite(kRowsId, first, end);
  }
  void BeforeRelease() noexcept;

  Adapter& adapter;
  cache::MutationGuard& guard;
  engine::Session* session;
  std::size_t position{0};
  std::vector<float> logits;
  // MTP decode: a token already emitted but not evaluated yet, and the draft that follows it.
  std::optional<std::int32_t> mtp_pending, mtp_draft;
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
};

class Adapter final : public cache::Adapter {
public:
  Adapter(std::uint32_t context, std::size_t vocab, cache::Identity identity)
      : context_(context), vocab_(vocab), identity_(std::move(identity)) {
    layout_ = RowLayout();
    std::size_t row = 0;
    for (const auto& part : layout_)
      row += part.bytes;
    // the ring layout is the same for every session; measure it on a temporary one
    engine::Session* probe = engine::CreateSession();
    ring_layout_ = RingLayout(probe);
    engine::DestroySession(probe);
    ring_bytes_ = ring_layout_.empty() ? 0 : ring_layout_.back().offset + ring_layout_.back().bytes;
    descriptors_ = {
        {.id = kRowsId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = row,
         .rows_per_chunk = kChunkRows},
        {.id = kRingId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kPrivateState,
         .state_bytes = ring_bytes_},
        {.id = kLogitsId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kPrivateState,
         .state_bytes = vocab * sizeof(float)},
    };
  }

  std::vector<cache::BackingClass> BackingPlan(std::size_t ram) const override {
    const auto budget = ram > kBackingReserve ? (ram - kBackingReserve) / 10 * 9 : 0;
    const auto blocks = budget > kBackingHeader
                            ? (budget - kBackingHeader) / (kBackingPage + kBackingBlockMetadata)
                            : 0;
    if (!blocks)
      return {};
    return {{kBackingPage, blocks, kBackingHeader + blocks * kBackingBlockMetadata}};
  }
  cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = true};
  }
  std::span<const cache::ComponentDescriptor> Components() const override { return descriptors_; }
  cache::Identity CompatibilityIdentity() const override { return identity_; }
  std::unique_ptr<cache::Slot> CreateSlot(cache::MutationGuard& guard) override {
    return std::make_unique<Slot>(*this, guard);
  }
  std::vector<cache::ComponentPosition> Positions(const cache::Slot& slot) const override {
    const auto& state = As(slot);
    if (!state.IsValid())
      throw std::logic_error("cannot query an invalid MiMo slot");
    return PositionsAt(state.position);
  }
  std::vector<Rows> PlanPrefill(const cache::Slot& slot, Rows first, Rows end) const override {
    const auto& state = As(slot);
    if (!state.IsValid() || first > end || end > context_)
      throw std::invalid_argument("invalid MiMo prefill plan");
    const Rows batch = static_cast<Rows>(engine::GetInfo().ubatch);
    std::vector<Rows> result;
    while (first < end) {
      first += std::min(end - first, batch);
      result.push_back(first);
    }
    return result;
  }
  void BeginRestore(cache::Slot& slot, std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    if (state.restoring || state.failed || state.pending)
      throw std::logic_error("reset failed restores and settle transfers before BeginRestore");
    if (positions.size() != descriptors_.size())
      throw std::invalid_argument("incomplete MiMo restore positions");
    std::vector<cache::ComponentPosition> ordered;
    for (const auto& d : descriptors_) {
      if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
        throw std::invalid_argument("missing or duplicate MiMo frontier");
      ordered.push_back(*std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
    }
    const auto n = ordered.front().valid_rows;
    // A frontier at the context end leaves no row to decode: refused, as
    // deepseek41flash's adapter does; the host then prefills instead.
    if (n >= context_)
      throw std::invalid_argument("MiMo restore frontier at the context end");
    if (!n || ordered != PositionsAt(n))
      throw std::invalid_argument("inconsistent MiMo component frontiers");
    state.guard.BeforeOverwrite(kRowsId, 0, context_);
    state.expected = std::move(ordered);
    state.coverage.assign(descriptors_.size(), {});
    state.logits.assign(vocab_, 0.0f);
    state.mtp_pending.reset();
    state.mtp_draft.reset();
    state.restoring = true;
  }
  cache::Completion CapturePrivate(const cache::Slot& slot, cache::ComponentId id,
                                   std::span<std::byte> bytes, cache::Stream& stream) override {
    return CapturePrivatePiece(slot, id, 0, bytes, stream);
  }
  cache::Completion CapturePrivatePiece(const cache::Slot& slot, cache::ComponentId id,
                                        std::size_t offset, std::span<std::byte> bytes,
                                        cache::Stream& stream) override {
    auto& state = As(const_cast<cache::Slot&>(slot));
    if (!state.IsValid() || state.position == 0 || state.logits.size() != vocab_)
      throw std::logic_error("cannot capture an empty or invalid MiMo slot");
    CheckPiece(id, offset, bytes.size());
    return Transfer(state, false, stream, [&](hip::TransferStream& transfer) {
      if (id == kLogitsId) {
        std::memcpy(bytes.data(), reinterpret_cast<const std::byte*>(state.logits.data()) + offset, bytes.size());
        return;
      }
      ForRing(state, offset, bytes.size(), [&](std::byte* device, std::size_t at, std::size_t n) {
        Check(hipMemcpyAsync(bytes.data() + at, device, n, hipMemcpyDeviceToHost, transfer.Native()));
      });
    });
  }
  cache::Completion LoadPrivate(cache::Slot& slot, cache::ComponentId id,
                                std::span<const std::byte> bytes, cache::Stream& stream) override {
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  }
  cache::Completion LoadPrivatePiece(cache::Slot& slot, cache::ComponentId id, std::size_t offset,
                                     std::span<const std::byte> bytes, cache::Stream& stream) override {
    auto& state = As(slot);
    if (!state.restoring || state.failed)
      throw std::logic_error("MiMo load requires an unfailed restore");
    try {
      CheckPiece(id, offset, bytes.size());
      {
        const std::lock_guard lock(state.jobs_mutex);
        state.coverage[id == kRingId ? 1 : 2].emplace_back(offset, offset + bytes.size());
      }
      return Transfer(state, true, stream, [&](hip::TransferStream& transfer) {
        if (id == kLogitsId) {
          std::memcpy(reinterpret_cast<std::byte*>(state.logits.data()) + offset, bytes.data(), bytes.size());
          return;
        }
        ForRing(state, offset, bytes.size(), [&](std::byte* device, std::size_t at, std::size_t n) {
          Check(hipMemcpyAsync(device, bytes.data() + at, n, hipMemcpyHostToDevice, transfer.Native()));
        });
      });
    } catch (...) {
      state.failed = true;
      throw;
    }
  }
  cache::Completion CopyRowsOut(const cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
                                std::span<std::byte> bytes, cache::Stream& stream) override {
    auto& state = As(const_cast<cache::Slot&>(slot));
    if (!state.IsValid())
      throw std::logic_error("cannot read an invalid MiMo slot");
    const auto row = descriptors_[0].row_bytes;
    if (id != kRowsId || first > end || end > state.position || bytes.size() != (end - first) * row)
      throw std::invalid_argument("invalid MiMo row capture");
    return Transfer(state, false, stream, [&](hip::TransferStream& transfer) {
      if (bytes.empty())
        return;
      for (const auto& part : layout_) {
        const auto* source =
            static_cast<const std::byte*>(engine::Rows(state.session, part.layer, part.part, nullptr)) +
            first * part.bytes;
        Check(hipMemcpy2DAsync(bytes.data() + part.offset, row, source, part.bytes, part.bytes, end - first,
                               hipMemcpyDeviceToHost, transfer.Native()));
      }
    });
  }
  cache::Completion CopyRowsIn(cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
                               std::span<const std::byte> bytes, cache::Stream& stream) override {
    auto& state = As(slot);
    if (!state.restoring || state.failed)
      throw std::logic_error("MiMo load requires an unfailed restore");
    try {
      const auto row = descriptors_[0].row_bytes;
      if (id != kRowsId || first > end || end > state.expected[0].valid_rows ||
          bytes.size() != (end - first) * row)
        throw std::invalid_argument("invalid MiMo row restore");
      {
        const std::lock_guard lock(state.jobs_mutex);
        state.coverage[0].emplace_back(first * row, end * row);
      }
      return Transfer(state, true, stream, [&](hip::TransferStream& transfer) {
        if (bytes.empty())
          return;
        for (const auto& part : layout_) {
          auto* destination =
              static_cast<std::byte*>(engine::Rows(state.session, part.layer, part.part, nullptr)) +
              first * part.bytes;
          Check(hipMemcpy2DAsync(destination, part.bytes, bytes.data() + part.offset, row, part.bytes,
                                 end - first, hipMemcpyHostToDevice, transfer.Native()));
        }
      });
    } catch (...) {
      state.failed = true;
      throw;
    }
  }
  bool Validate(cache::Slot& slot, std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    if (!state.restoring)
      throw std::logic_error("MiMo validation requires an active restore");
    const auto refuse = [&] {
      state.failed = true;
      return false;
    };
    if (state.failed || state.pending || positions.size() != state.expected.size())
      return refuse();
    for (std::size_t i = 0; i < state.expected.size(); ++i) {
      if (std::ranges::count(positions, state.expected[i]) != 1)
        return refuse();
      const auto& d = descriptors_[i];
      const auto total = d.row_bytes ? state.expected[i].valid_rows * d.row_bytes : d.state_bytes;
      if (!Covered(state.coverage[i], total))
        return refuse();
    }
    state.position = state.expected.front().valid_rows;
    state.restoring = false;
    state.coverage.clear();
    state.expected.clear();
    return true;
  }
  bool Invalidate(cache::Slot& slot) noexcept override {
    Slot* resetting = nullptr;
    try {
      auto& state = As(slot);
      if (state.pending)
        return false;
      resetting = &state;
      state.BeforeRelease();
      state.position = 0;
      state.logits.clear();
      state.mtp_pending.reset();
      state.mtp_draft.reset();
      state.failed = false;
      state.restoring = false;
      state.expected.clear();
      state.coverage.clear();
      state.guard.AfterReset();
      return true;
    } catch (...) {
      if (resetting)
        resetting->failed = true;
      return false;
    }
  }

  Slot& As(cache::Slot& slot) const {
    auto& state = dynamic_cast<Slot&>(slot);
    if (&state.adapter != this)
      throw std::invalid_argument("slot belongs to another MiMo adapter");
    return state;
  }
  const Slot& As(const cache::Slot& slot) const { return As(const_cast<cache::Slot&>(slot)); }
  std::uint32_t Context() const { return context_; }

private:
  std::vector<cache::ComponentPosition> PositionsAt(Rows tokens) const {
    return {{kRowsId, tokens}, {kRingId, tokens}, {kLogitsId, tokens}};
  }
  void CheckPiece(cache::ComponentId id, std::size_t offset, std::size_t size) const {
    const std::size_t total = id == kLogitsId ? vocab_ * sizeof(float) : id == kRingId ? ring_bytes_ : 0;
    if ((id != kLogitsId && id != kRingId) || offset > total || size > total - offset)
      throw std::invalid_argument("invalid MiMo private piece");
  }
  // Calls fn(device pointer, offset in the piece, bytes) for each ring tensor range the piece covers.
  void ForRing(Slot& state, std::size_t offset, std::size_t size,
               const std::function<void(std::byte*, std::size_t, std::size_t)>& fn) const {
    const std::size_t end = offset + size;
    for (const auto& part : ring_layout_) {
      const std::size_t a = std::max(offset, part.offset), b = std::min(end, part.offset + part.bytes);
      if (a >= b)
        continue;
      auto* device = static_cast<std::byte*>(engine::Rows(state.session, part.layer, part.part, nullptr));
      fn(device + (a - part.offset), a - offset, b - a);
    }
  }
  cache::Completion Transfer(Slot& state, bool load, cache::Stream& stream,
                             const std::function<void(hip::TransferStream&)>& submit) {
    auto& hip_stream = dynamic_cast<hip::TransferStream&>(stream);
    auto job = std::make_shared<Slot::Job>();
    job->owner = &state;
    job->load = load;
    auto signal = std::make_unique<Slot::Signal>(job);
    {
      const std::lock_guard lock(state.jobs_mutex);
      std::erase_if(state.jobs, [](const auto& previous) { return previous->Settled(); });
      state.jobs.push_back(job);
    }
    ++state.pending;
    try {
      submit(hip_stream);
      job->completion.emplace(hip_stream.Complete());
    } catch (...) {
      (void)hip_stream.Synchronize();
      job->result = TransferResult::kFailed;
      --state.pending;
      if (load)
        state.failed = true;
      throw;
    }
    return cache::Completion(std::move(signal));
  }

  std::uint32_t context_;
  std::size_t vocab_;
  cache::Identity identity_;
  std::vector<RowPart> layout_;
  std::vector<RingPart> ring_layout_;
  std::size_t ring_bytes_{0};
  std::vector<cache::ComponentDescriptor> descriptors_;
};

Slot::~Slot() {
  for (const auto& job : jobs)
    (void)job->Wait();
  BeforeRelease();
  engine::DestroySession(session);
}

void Slot::BeforeRelease() noexcept { guard.BeforeRelease(kRowsId, 0, adapter.Context()); }

// A prompt with images: their pixels and where their rows go.
struct ImageContext final : ext::TextPromptContext {
  std::shared_ptr<const vision::Prompt> prompt;
};

class State final : public ext::TextRunnerState {
public:
  State(Adapter& adapter, Slot& slot) : adapter_(&adapter), slot_(&slot) {}
  void Invalidate() noexcept override { (void)adapter_->Invalidate(*slot_); }
  Slot& slot() const { return *slot_; }

  // The current request's images; each is encoded on its first prefill step
  // and its rows are released once prefill has passed it.
  void SetImages(std::shared_ptr<const vision::Prompt> prompt) {
    if (prompt != images_) {
      images_ = std::move(prompt);
      embeddings_.clear();
    }
  }
  const vision::Prompt* images() const { return images_.get(); }
  const std::vector<float>& Embedding(vision::Encoder& encoder, std::size_t index) {
    auto& rows = embeddings_[index];
    if (rows.empty())
      rows = encoder.Encode(*images_->images.at(index).pixels);
    return rows;
  }
  void ReleaseEmbedding(std::size_t index) { embeddings_.erase(index); }

private:
  Adapter* adapter_;
  Slot* slot_;
  std::shared_ptr<const vision::Prompt> images_;
  std::map<std::size_t, std::vector<float>> embeddings_;
};

State& RequireState(ext::TextRunnerState& state) {
  auto* mimo = dynamic_cast<State*>(&state);
  if (!mimo)
    throw std::invalid_argument("not a MiMo runner state");
  return *mimo;
}
const State& RequireState(const ext::TextRunnerState& state) {
  return RequireState(const_cast<ext::TextRunnerState&>(state));
}

class Runner final : public ext::HipTextModelRunner {
public:
  Runner(std::unique_ptr<Tokenizer> tokenizer, std::uint32_t context, std::size_t sessions,
         std::string fingerprint, std::optional<sampling::TextSamplingDefaults> sampling_defaults,
         std::shared_ptr<vision::Encoder> vision, std::string vision_identity)
      : tokenizer_(std::move(tokenizer)),
        end_of_text_(tokenizer_->Find("<|endoftext|>")),
        context_(context),
        sessions_(sessions),
        sampling_defaults_(std::move(sampling_defaults)),
        vision_(std::move(vision)),
        vision_identity_(std::move(vision_identity)) {
    std::ostringstream id;
    id << "schema=gufo-text-continuation-v2\n"
       << "model_kind=mimo-v26\n";
    if (!fingerprint.empty())
      id << "artifact_id=" << ext::kGgufIdentityScheme << ':' << fingerprint << '\n';
    else
      id << "model_instance=" << static_cast<const void*>(this) << '\n';
    id << "tokenizer=qwen2-bpe-nfc-v1\n"
       << "chat_template=mimo-v26-v1\n"
       << "state_abi=" << kStateAbi << '\n'
       << "payload_layout=mimo-v26-full-kv-f16-swa-ring256-f16-v1\n"
       // Up to 0.1.4, flash attention added up V in F16 on RDNA3, so at long context the K and V of every layer
       // after the first full-attention one were wrong. A new identity keeps a disk cache written then from being
       // restored (Gufo keys disk entries by this identity, not by the extension's version).
       << "attention=vkq-f32\n"
       << "context_tokens=" << context_ << '\n'
       << "prefill_ubatch=" << engine::GetInfo().ubatch << '\n';
    const auto canonical = id.str();
    identity_.assign(canonical.begin(), canonical.end());
  }
  ~Runner() override { engine::Shutdown(); }

  std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                                                              std::size_t ram) const override {
    (void)ram;
    auto adapter = std::make_unique<Adapter>(context_, static_cast<std::size_t>(engine::GetInfo().vocab), identity_);
    return hip::CreateHipComponentCacheResources(std::move(adapter), ledger,
                                                 {[] { return ext::HostSnapshotCeilingBytes(); },
                                                  [](std::string_view message) { Log(message); },
                                                  [](std::string_view message) { Log(message); },
                                                  kBatchTransferStreams + sessions_});
  }
  std::unique_ptr<ext::TextRunnerState> BindComponentState(cache::Adapter& adapter,
                                                           cache::Slot& slot) const override {
    auto& mimo = dynamic_cast<Adapter&>(adapter);
    return std::make_unique<State>(mimo, mimo.As(slot));
  }
  void ReconcileComponentState(ext::TextRunnerState& state, std::size_t position) const override {
    if (RequireState(state).slot().position != position)
      throw std::logic_error("MiMo component state position differs");
  }

  ext::TextRunnerDescriptor Descriptor() const override {
    const auto ubatch = static_cast<std::size_t>(engine::GetInfo().ubatch);
    return {
        .model_id = std::string(kModelId),
        .state_abi = std::string(kStateAbi),
        .max_context = context_,
        .capabilities =
            ext::TextRunnerCapabilities{
                .supports_vision = vision_ != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                // MTP: DecodeStep emits one or two tokens per verification pass
                .multi_token_decode = engine::HasMtp(),
                .prefix_reuse = true,
            },
        .sampling_defaults = sampling_defaults_,
        .scheduling = {.pass_tokens = ubatch, .max_layer_groups = 1u, .max_yield_decode_width = 1u},
    };
  }
  ext::TextRunnerResourceClaim ResourceClaim() const override {
    const auto& info = engine::GetInfo();
    std::size_t free_bytes = 0, total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    const std::size_t vision_bytes = vision_ ? vision_->WeightBytes() + vision_->ComputeBytes() : 0;
    return {
        .resident_weights_bytes =
            info.resident_bytes + info.expert_cache_bytes + info.staging_bytes + info.compute_bytes + vision_bytes,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = info.session_bytes,
        // The engine allocates its compute buffer at its peak during load and every session shares it, so
        // nothing more per session; set, so Gufo checks --sessions x per_request_state_bytes against the free
        // memory (unset skips that check).
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = std::min(ext::HostSnapshotBudgetBytes(), kRamCacheCapBytes),
        .retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }
  std::vector<ext::TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  std::shared_ptr<const sampling::ConstraintVocabulary> BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(tokenizer_->VocabSize(), [this](std::uint32_t id) {
      const auto token = static_cast<std::int32_t>(id);
      return sampling::ConstraintVocabulary::Piece{tokenizer_->Piece(token), IsStop(token)};
    });
  }
  std::uint32_t VocabularySize() const override { return static_cast<std::uint32_t>(tokenizer_->VocabSize()); }
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  std::optional<sampling::JsonConstraint::ToolSyntax> ToolGrammarSyntax(const ext::ChatRequest&) const override {
    return ToolGrammar();
  }
  ext::InitialOutputState InitialOutputState(const ext::ChatRequest& request) const override {
    return InitialOutput(request);
  }

  // Raw prompts map control-token spellings to their tokens, as llama-server's
  // /completion and the chat template's framing do.
  std::vector<ext::TextRunnerToken> Tokenize(std::string_view text) const override {
    return Convert(tokenizer_->EncodeWithSpecial(text));
  }
  std::optional<std::vector<ext::TextRunnerToken>> RenderAndTokenize(const ext::ChatRequest& request) const override {
    const auto pieces = RenderChat(request);
    std::vector<std::pair<std::string_view, bool>> views;
    views.reserve(pieces.size());
    for (const auto& piece : pieces)
      views.emplace_back(piece.text, piece.framing);
    auto tokens = Convert(tokenizer_->EncodePieces(views));
    if (tokens.empty())
      return std::nullopt;
    return tokens;
  }
  std::optional<std::string> RenderPrompt(const ext::ChatRequest& request) const override {
    return JoinPieces(RenderChat(request));
  }
  std::optional<ext::TextPreparedPrompt> PreparePrompt(const ext::ChatRequest& request) const override {
    if (!HasImages(request)) {
      auto tokens = RenderAndTokenize(request);
      if (!tokens)
        return std::nullopt;
      return ext::TextPreparedPrompt{std::move(*tokens), nullptr};
    }
    auto expanded = ExpandImages(request, context_, false);
    if (!expanded)
      return std::nullopt;
    auto prompt = std::make_shared<const vision::Prompt>(std::move(*expanded));
    auto context = std::make_shared<ImageContext>();
    context->cache_identity = prompt->cache_identity;
    // A prefix that ends before an image's first row holds only the earlier images.
    for (const auto& image : prompt->images) {
      const auto identity = prompt->IdentityForPrefix(image.offset);
      context->cache_prefixes.push_back({image.offset, {identity.begin(), identity.end()}});
    }
    context->prompt = prompt;
    return ext::TextPreparedPrompt{Convert(prompt->tokens), std::move(context)};
  }
  std::optional<std::size_t> CountPromptTokens(const ext::ChatRequest& request) const override {
    if (!HasImages(request))
      return ext::TextModelRunner::CountPromptTokens(request);
    // Sized without a context limit, so oversized prompts can still be reported; the image count is
    // still bounded by the context (CheckImageBudget), and no pixels are kept.
    const auto expanded = ExpandImages(request, std::numeric_limits<std::size_t>::max(), true);
    if (!expanded)
      return std::nullopt;
    return expanded->tokens.size();
  }
  void SetPromptContext(ext::TextRunnerState& state, std::shared_ptr<const ext::TextPromptContext> context) const override {
    std::shared_ptr<const vision::Prompt> prompt;
    if (context) {
      const auto* images = dynamic_cast<const ImageContext*>(context.get());
      if (!images)
        throw std::invalid_argument("invalid MiMo prompt context");
      prompt = images->prompt;
    }
    RequireState(state).SetImages(std::move(prompt));
  }
  std::string Decode(std::span<const ext::TextRunnerToken> tokens) const override {
    std::string text;
    for (const auto token : tokens)
      text += tokenizer_->Piece(Token(token));
    return text;
  }

  ext::TextPrefillStep Prefill(ext::TextRunnerState& state, std::span<const ext::TextRunnerToken> prompt,
                               std::size_t offset, std::size_t max_input_tokens) const override {
    auto& slot = RequireState(state).slot();
    if (offset != slot.position)
      throw std::logic_error("MiMo prefill offset does not match its state");
    slot.mtp_pending.reset();
    slot.mtp_draft.reset();
    if (offset >= prompt.size())
      throw std::logic_error("MiMo prefill has no remaining input");
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, static_cast<std::size_t>(engine::GetInfo().ubatch)});
    if (offset + consumed > context_)
      throw std::invalid_argument("MiMo prompt exceeds the context");
    std::vector<std::int32_t> tokens;
    tokens.reserve(consumed);
    for (std::size_t i = offset; i < offset + consumed; ++i)
      tokens.push_back(Token(prompt[i]));
    // The rows of the images this step covers; attention is causal, so a step may end inside an image.
    std::vector<engine::InputRows> rows;
    std::vector<std::size_t> finished;  // images whose last row this step evaluates
    auto& mimo = RequireState(state);
    if (const auto* images = mimo.images()) {
      const auto dim = static_cast<std::size_t>(vision_ ? vision_->Dim() : 0);
      for (std::size_t i = 0; i < images->images.size(); ++i) {
        const auto& image = images->images[i];
        const std::size_t first = image.offset, end = first + image.grid.Tokens();
        if (end <= offset || first >= offset + consumed)
          continue;
        if (!vision_)
          throw std::logic_error("MiMo image prompt without an encoder");
        if (end > prompt.size() || prompt[first] != static_cast<ext::TextRunnerToken>(vision::kImagePadToken))
          throw std::logic_error("MiMo image rows do not match the prompt");
        const std::vector<float>* embedding = nullptr;
        {
          const std::lock_guard lock(engine_mutex_);
          embedding = &mimo.Embedding(*vision_, i);
        }
        const std::size_t from = std::max(first, offset), to = std::min(end, offset + consumed);
        rows.push_back({static_cast<int>(from - offset), static_cast<int>(to - from), embedding->data() + (from - first) * dim});
        if (to == end)
          finished.push_back(i);
      }
    }
    Evaluate(slot, tokens, rows);
    if (engine::HasMtp()) {
      // the NextN layer's rows for the chunk's last positions (its window), then the last hidden row
      const std::lock_guard lock(engine_mutex_);
      const int n = static_cast<int>(tokens.size()), m = std::min(n, 128);
      std::vector<int> cols;
      for (int i = 0; i < m; ++i) cols.push_back(n - m + i - 1);
      (void)engine::MtpDraft(slot.session, static_cast<int>(offset) + n - m,
                             std::span<const std::int32_t>(tokens.data() + n - m, m), cols);
      engine::SaveHidden(slot.session, n - 1);
    }
    for (const std::size_t i : finished)
      mimo.ReleaseEmbedding(i);
    return {.consumed_tokens = consumed, .decode_ready = slot.position == prompt.size()};
  }
  ext::TextDecodeSelection SelectNext(ext::TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& slot = RequireState(state).slot();
    if (slot.position >= context_)
      return {.stop = true, .piece = {}};
    if (slot.logits.empty())
      throw std::logic_error("MiMo selection without logits");
    const auto token = sampler.Sample(slot.logits);
    const bool stop = state.stop_at_eos() && IsStop(static_cast<std::int32_t>(token));
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : tokenizer_->Piece(Token(token)),
            .logprobs = sampling::CollectLogprobs(slot.logits, token, sampler.config().logprobs)};
  }
  void Advance(ext::TextRunnerState& state, ext::TextRunnerToken token) const override {
    auto& slot = RequireState(state).slot();
    if (slot.position >= context_)
      throw std::invalid_argument("MiMo decode exceeds the context");
    const std::int32_t t = Token(token);
    if (slot.mtp_pending && *slot.mtp_pending != t)
      throw std::logic_error("MiMo advance differs from the emitted token");
    Evaluate(slot, {&t, 1});
    // a pending token is evaluated now; left set, the next DecodeStep would evaluate it again
    slot.mtp_pending.reset();
    slot.mtp_draft.reset();
    if (engine::HasMtp()) {
      const std::lock_guard lock(engine_mutex_);
      (void)engine::MtpDraft(slot.session, static_cast<int>(slot.position) - 1, {&t, 1}, std::vector<int>{-1});
      engine::SaveHidden(slot.session, 0);
    }
  }
  // MTP decode: verify [pending, draft] in one pass. The sample after `pending` is emitted; when it equals the
  // draft, the sample after the draft is emitted too. The last emitted token is evaluated by the next step
  // (it is `pending`), as Gufo's DSpark runner leaves its bonus token.
  ext::TextDecodeStep DecodeStep(ext::TextRunnerState& state, std::size_t max_tokens,
                                 sampling::SamplerState& sampler) const override {
    if (!engine::HasMtp())
      return ext::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    ext::TextDecodeStep step;
    if (max_tokens == 0)
      return step;
    auto& slot = RequireState(state).slot();
    const std::size_t vocab = tokenizer_->VocabSize();
    // The host accepts the emitted tokens into `sampler` after the step; a second token in the same step is
    // sampled from a copy that has accepted the first, and the copy's RNG state goes back to `sampler`
    // (as Gufo's DSpark runner does).
    sampling::SamplerState local = sampler;
    struct RngBack {
      sampling::SamplerState& to;
      sampling::SamplerState& from;
      ~RngBack() { to.SetRngState(from.rng_state()); }
    } rng_back{sampler, local};
    const auto emit = [&](std::int32_t token, const float* logits) {
      auto lp = sampling::CollectLogprobs({logits, vocab}, static_cast<ext::TextRunnerToken>(token),
                                          sampler.config().logprobs);
      if (state.stop_at_eos() && IsStop(token)) {
        step.stop = true;
        step.terminal_logprobs = std::move(lp);
        return true;
      }
      step.selections.push_back({.stop = false,
                                 .token = static_cast<ext::TextRunnerToken>(token),
                                 .piece = tokenizer_->Piece(token),
                                 .logprobs = std::move(lp)});
      local.Accept(static_cast<sampling::TokenId>(token));
      return step.selections.size() >= max_tokens;
    };
    const auto sample = [&](const float* logits) {
      return static_cast<std::int32_t>(local.Sample(std::span<const float>(logits, vocab)));
    };
    if (!slot.mtp_pending) {
      if (slot.position >= context_)
        return {.stop = true};
      if (slot.logits.empty())
        throw std::logic_error("MiMo selection without logits");
      const std::int32_t t = sample(slot.logits.data());
      const bool done = emit(t, slot.logits.data());
      if (step.stop)
        return step;
      slot.mtp_pending = t;
      slot.mtp_draft.reset();
      if (done)
        return step;
    }
    const std::lock_guard lock(engine_mutex_);
    const int P = static_cast<int>(slot.position);
    const std::int32_t q = *slot.mtp_pending;
    if (slot.position + 2 > context_) {
      // no room to verify a draft: evaluate the pending token alone
      slot.BeforeWrite(slot.position, slot.position + 1);
      slot.logits = engine::Forward(slot.session, {&q, 1}, P);
      slot.position += 1;
      slot.mtp_pending.reset();
      slot.mtp_draft.reset();
      engine::SaveHidden(slot.session, 0);
      return step;
    }
    if (!slot.mtp_draft)
      slot.mtp_draft = engine::MtpDraft(slot.session, P, {&q, 1}, std::vector<int>{-1});
    const std::int32_t d = *slot.mtp_draft;
    const std::int32_t pair[2] = {q, d};
    slot.BeforeWrite(slot.position, slot.position + 2);
    std::vector<float> v;
    try {
      v = engine::Forward(slot.session, pair, P, {}, 2);
    } catch (...) {
      slot.logits.clear();
      slot.failed = true;
      throw;
    }
    ++step.draft_rounds;
    ++step.draft_tokens;
    slot.mtp_draft.reset();
    const float* l1 = v.data();
    const float* l2 = v.data() + vocab;
    const std::int32_t t = sample(l1);
    if (t == d) {
      ++step.draft_accepted_tokens;
      slot.mtp_pending.reset();
      if (emit(t, l1) || step.stop) {
        // an accepted stop token is not emitted, so it is not part of the history either
        slot.position += step.stop ? 1 : 2;
        slot.logits.assign(step.stop ? l1 : l2, (step.stop ? l1 : l2) + vocab);
        engine::SaveHidden(slot.session, step.stop ? 0 : 1);
        return step;
      }
      slot.position += 2;
      slot.logits.assign(l2, l2 + vocab);
      engine::SaveHidden(slot.session, 1);
      const std::int32_t b = sample(l2);
      emit(b, l2);
      if (step.stop)
        return step;
      slot.mtp_pending = b;
      const std::int32_t rows2[2] = {d, b};
      slot.mtp_draft = engine::MtpDraft(slot.session, P + 1, rows2, std::vector<int>{0, 1});
      return step;
    }
    slot.position += 1;
    slot.mtp_pending.reset();
    slot.logits.assign(l1, l1 + vocab);
    engine::SaveHidden(slot.session, 0);
    emit(t, l1);
    if (step.stop)
      return step;
    slot.mtp_pending = t;
    slot.mtp_draft = engine::MtpDraft(slot.session, P + 1, {&t, 1}, std::vector<int>{0});
    return step;
  }
  std::size_t CheckpointPosition(const ext::TextRunnerState& state) const override {
    return RequireState(state).slot().position;
  }

private:
  static bool HasImages(const ext::ChatRequest& request) {
    return std::ranges::any_of(request.messages, [](const auto& m) { return !m.images.empty(); });
  }
  // The rendered prompt with each image placeholder expanded into its rows.
  std::optional<vision::Prompt> ExpandImages(const ext::ChatRequest& request, std::size_t max_context, bool size_only) const {
    if (!vision_)
      throw std::invalid_argument(
          "image input requires MiMo-V2.6-Flash's vision projector (--mmproj mmproj-MiMo-V2.6-Flash-MOPD-BF16.gguf)");
    const auto rendered = RenderAndTokenize(request);
    if (!rendered)
      return std::nullopt;
    const std::vector<std::int32_t> tokens(rendered->begin(), rendered->end());
    std::vector<vision::ImageInput> images;
    for (const auto& message : request.messages)
      for (const auto& image : message.images)
        images.push_back({image.bytes, image.detail == ext::ChatMessage::ImageDetail::kLow});
    return vision::Expand(tokens, images, vision_identity_, max_context, context_, size_only);
  }
  static std::vector<ext::TextRunnerToken> Convert(const std::vector<std::int32_t>& tokens) {
    return {tokens.begin(), tokens.end()};
  }
  // <|im_end|> (the GGUF's EOS) ends a turn; <|endoftext|> ends the text.
  bool IsStop(std::int32_t token) const { return token == tokenizer_->Eos() || token == end_of_text_; }
  std::int32_t Token(ext::TextRunnerToken token) const {
    if (token >= tokenizer_->VocabSize())
      throw std::invalid_argument("MiMo token id out of range");
    return static_cast<std::int32_t>(token);
  }
  void Evaluate(Slot& slot, std::span<const std::int32_t> tokens, std::span<const engine::InputRows> rows = {}) const {
    const std::lock_guard lock(engine_mutex_);
    const auto first = slot.position;
    slot.BeforeWrite(first, first + tokens.size());
    try {
      slot.logits = engine::Forward(slot.session, tokens, static_cast<int>(first), rows);
    } catch (...) {
      // Rows past the frontier may hold partial writes, and the rings may have
      // moved: the slot is no longer a valid prefix of anything.
      slot.logits.clear();
      slot.failed = true;
      throw;
    }
    slot.position = first + tokens.size();
  }

  std::unique_ptr<Tokenizer> tokenizer_;
  std::int32_t end_of_text_;
  std::uint32_t context_;
  std::size_t sessions_;
  std::optional<sampling::TextSamplingDefaults> sampling_defaults_;
  cache::Identity identity_;
  std::shared_ptr<vision::Encoder> vision_;
  std::string vision_identity_;
  mutable std::mutex engine_mutex_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateRunner(const ext::TextRunnerOptions& options, std::string* error) {
  const auto fail = [&](std::string message) -> std::shared_ptr<ext::TextModelRunner> {
    if (error)
      *error = std::move(message);
    return nullptr;
  };
  try {
    // This model drafts with its own NextN layer, which runs by default and is turned off with
    // --mtp-draft 0. It takes no draft model of its own, so the other backends have nothing here.
    if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled)
      return fail("MiMo-V2.6-Flash drafts with --mtp-draft (on by default), not through "
                  "--speculative");
    if (options.session_count == 0)
      return fail("HTTP session count must be at least one");
    std::shared_ptr<const core::GgufReader> reader = options.reader;
    if (!reader) {
      std::string open_error;
      auto owner = core::GgufReader::OpenFile(options.model_path, &open_error, {.allow_unsized_tensors = true});
      if (!owner)
        return fail("Failed to open GGUF: " + open_error);
      reader = std::move(owner);
    }
    std::string tokenizer_error;
    auto tokenizer = Tokenizer::FromGguf(*reader, &tokenizer_error);
    if (!tokenizer)
      return fail("MiMo tokenizer: " + tokenizer_error);
    // DecodeStep strides the engine's logits rows by the tokenizer's size: they must be the embedding's rows
    std::string config_error;
    const auto config = ReadConfig(GgufMetadata(*reader), &config_error);
    if (!config)
      return fail("MiMo-V2.6-Flash GGUF: " + config_error);
    if (tokenizer->VocabSize() != static_cast<std::size_t>(config->n_vocab))
      return fail("MiMo tokenizer has " + std::to_string(tokenizer->VocabSize()) + " tokens, the embedding " +
                  std::to_string(config->n_vocab) + " rows");
    engine::Options engine_options;
    engine_options.model_path = options.model_path;
    engine_options.context = options.max_context ? static_cast<int>(options.max_context) : kDefaultContext;
    ApplyProviderOptions(options.provider_options, engine_options);
    engine::Load(engine_options);
    // From here no Runner exists yet to stop the engine's threads; a joinable admission thread at exit would
    // terminate the process. Stop them on every failure path below.
    struct StopOnFailure {
      bool armed = true;
      ~StopOnFailure() {
        if (armed)
          engine::Shutdown();
      }
    } stop_on_failure;
    // Vision is opt-in: only an explicit --mmproj loads it (1.36 GiB of BF16 weights on the GPU, plus
    // its compute buffer, allocated here by the warmup).
    std::shared_ptr<vision::Encoder> vision;
    std::string vision_identity;
    if (!options.vision_model_path.empty()) {
      try {
        vision = std::make_shared<vision::Encoder>(options.vision_model_path, engine::Backend(), true);
        if (vision->Dim() != engine::GetInfo().n_embd)
          throw std::runtime_error("projector width " + std::to_string(vision->Dim()) + " is not the model's");
        vision->Warmup();
        vision_identity = vision::MmprojIdentity(options.vision_model_path);
      } catch (const std::exception& e) {
        return fail(std::string("Invalid MiMo-V2.6-Flash --mmproj: ") + e.what());
      }
      Log("vision projector loaded: " + std::to_string(vision->WeightBytes()) + " weight bytes, " +
          std::to_string(vision->ComputeBytes()) + " compute bytes");
    }
    std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
    if (!options.disk_cache.directory.empty() && fingerprint.empty())
      fingerprint = core::GgufIdentityHex(*reader);
    auto runner = std::make_shared<Runner>(std::move(tokenizer), static_cast<std::uint32_t>(engine_options.context),
                                           options.session_count, std::move(fingerprint), ProbeSamplingDefaults(*reader),
                                           std::move(vision), std::move(vision_identity));
    stop_on_failure.armed = false;  // the Runner stops the engine from now on
    return runner;
  } catch (const std::exception& e) {
    return fail(std::string("MiMo-V2.6-Flash load failed: ") + e.what());
  }
}

}  // namespace gufo::models::mimo_v26
