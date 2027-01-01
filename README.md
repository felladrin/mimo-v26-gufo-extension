# mimo-v26-gufo-extension

A [Gufo](https://gufo.blog) extension (id `mimo_v26`) that serves [MiMo-V2.6-Flash-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD) (MoE, 8 of 256 routed experts per token, hybrid sliding-window and full attention) on a single AMD Strix Halo with 128 GB of unified memory.

It reads the [AesSedai/MiMo-V2.6-Flash-MOPD-GGUF](https://huggingface.co/AesSedai/MiMo-V2.6-Flash-MOPD-GGUF) `BPW2.5` files (90.1 GiB, GGUF architecture `mimo2`), keeps every routed expert in GPU memory, and runs each forward pass as one ggml (HIP) graph. Decode drafts one token per step with the model's NextN (MTP) layer and checks it in the same pass as the next token.

Status: 1.1.1. Text, images and tool calls. Maintainer: [@felladrin](https://github.com/felladrin).

Supported: Linux on Strix Halo (gfx1151), with Gufo 0.42.0 to 0.46.0 (extension API 0.3.92 to 0.3.154). The extension includes an experimental Gufo header (`gufo/ext/experimental/host_allocations.hpp`), which carries no API promise, so a newer Gufo needs a new release. Gufo 0.41.0 can't read that upper bound: there, use 0.1.1. Every number below was measured on Gufo 0.41.0; prefill was 2.1 % slower on 0.42.0 in the same session (337.69 against 345.00 tok/s).

Agent use (tool calls) needs Gufo 0.44.0 or newer. MiMo sometimes writes a tool call right after `<think>`, inside its reasoning, and Gufo before 0.44.0 leaves it there: the reply has no tool call, and the agent stops without a word ([gufo-org/gufo#2184](https://github.com/gufo-org/gufo/pull/2184)).

## Numbers

Same machine (Strix Halo, gfx1151, 128 GB), same GGUF, a 33,475-token prompt and 256 generated tokens, through the OpenAI-compatible API:

| Engine | Sampling | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | --- | --- |
| Gufo 0.41.0 + this extension | temperature 0.8, top-k 40, top-p 0.95, min-p 0.05 | 348.20 | 26.21 |
| Gufo 0.41.0 + this extension | greedy | 344.81 | 27.50 |
| llama.cpp Vulkan b13146, `-ngl 99 -fa on -b 2048 -ub 2048 -np 1 -c 65536 --mmproj` | temperature 0.8, top-k 40, top-p 0.95, min-p 0.05 | 270.83 | 24.30 |

Both Gufo runs used `--mmproj`, the Q8_0 NextN layer (`--mtp-gguf`), `--context 65536`, `--prefill-ubatch 2048` and `--cache-ram-bytes 2147483648`. Peak GPU memory (GTT) was 97,524 MiB in the first one, and llama.cpp's 97,878 MiB. Since then the extension allocates its compute buffer at load for the deepest prefill pass the context allows (1.08 GiB at these settings), so its peak no longer depends on the prompt: 97,912 MiB, with the same speed (348.92 tok/s prefill, 27.52 tok/s greedy decode). Those two memory figures predate 0.1.4, which builds the attention mask in less memory, and the prefill figures predate 0.1.5, which sums attention in F32: on Gufo 0.45.0 it prefills this prompt 4.5 % slower than 0.1.4 (359.48 against 376.44 tok/s; see Releases). 1.1.0 prefills 37.0 % to 57.9 % faster than 1.0.0 in `model-bench` (see Releases).

Drafts are accepted 77 % to 97 % of the time with greedy sampling and 59 % to 93 % at temperature 0.8, depending on the text. Each accepted draft saves a decode step.

Output agrees with llama.cpp (same GGUF, `-np 1`) through Gufo's HTTP API. On prompts of 403, 3,772 and 20,664 tokens, all 16 greedy tokens match, with a mean difference in top log-probability of 0.022 to 0.029 and a max of 0.156.

## Install

```sh
gufo extension install /path/to/mimo-v26-gufo-extension --yes
gufo serve --sessions 1 llm --model /path/to/MiMo-V2.6-Flash-MOPD-BPW2.5-00001-of-00003.gguf \
  --mmproj /path/to/mmproj-MiMo-V2.6-Flash-MOPD-BF16.gguf \
  --mtp-gguf /path/to/mtp-MiMo-V2.6-Flash-MOPD-Q8_0.gguf \
  --context 65536 --prefill-ubatch 2048
```

The build vendors ggml and compiles for several minutes (`CMAKE_BUILD_PARALLEL_LEVEL` limits the build jobs).

Provider options (`serve`, `prompt`, `chat`, `bench`):

| Option | Default | Range | Meaning |
| --- | --- | --- | --- |
| `--expert-cache-gib` | 0 (every expert) | 0-120 | GPU memory for routed experts. Below the experts' size (84.3 GiB in `BPW2.5`), the missed experts run on the CPU; see Limits. |
| `--prefill-ubatch` | 2048 | 1-32768 (2 or more with `--mtp-draft 1`) | Prompt tokens per prefill pass. Up to 1.0.0, above 2048 the load failed. |
| `--mtp-draft` | 1 | 0 or 1 | Draft one token per decode step with the first NextN layer (only when every expert is in GPU memory). |
| `--mtp-gguf` | the model file's own NextN layer | file | A GGUF that holds the NextN layer, in llama.cpp's `mtp-*.gguf` sidecar format. Only that layer is read. |

The `mtp-MiMo-V2.6-Flash-MOPD-Q8_0.gguf` above is from [ggml-org/MiMo-V2.6-Flash-MOPD-GGUF](https://huggingface.co/ggml-org/MiMo-V2.6-Flash-MOPD-GGUF) (commit `fa1fa13`, sha256 `c2189e7130727e698f3b744859dc763da730fd00f4c42a2be2c613fc9d918b97`), and the mmproj from AesSedai's repo (commit `b6e95d5`).

`--mtp-gguf` matters: the `BPW2.5` file's own NextN layer is Q6_K, and its drafts were accepted 47 % of the time, against 69 % for a Q8_0 copy of the same layer on the same prompt.

Tool calls use the model's own format, Qwen3-Coder's XML (`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`), parsed by Gufo's Qwen tool-call dialect. Reasoning uses `<think>` and `</think>`. With thinking on, the prompt ends with `<think>`, so the reply starts inside the thought and Gufo keeps everything before `</think>` as reasoning. The model's template leaves that opener to the model. With 0.1.4, deep into long agent sessions, MiMo sometimes skipped it and still ended its thought with `</think>`, but that was the broken attention of 0.1.4 (see Releases): with the fix, MiMo opened the thought itself at 84,056 and 121,760 tokens, so the opener in the prompt is a guard. With thinking off, the prompt closes an empty `<think></think>`, as the model's template does.

### Containers: allow io_uring

If Gufo runs in a container (podman or Docker), its seccomp profile must allow `io_uring_setup` and `io_uring_register`. The default profiles block them, and Gufo uses them to pin its prompt cache memory. Copy the default profile (`/usr/share/containers/seccomp.json` for podman), add this rule to its `syscalls` list, and pass it with `--security-opt seccomp=/path/to/profile.json`:

```json
{ "names": ["io_uring_setup", "io_uring_register"], "action": "SCMP_ACT_ALLOW", "args": [] }
```

The container also needs `--ulimit memlock=-1:-1`.

### Images

`--mmproj` loads the vision encoder (MiMo-VL, ported from llama.cpp's `mtmd`). An image is resized (aspect kept, sides in multiples of 32 pixels) to at most 2,116 tokens, as llama.cpp does for this model.

### Memory

With every expert in GPU memory, `--context 65536` and `--mmproj`, the process holds about 95.4 GiB of GTT from load on, and 97,912 MiB (95.6 GiB) at the peak, and the lowest free memory (MemAvailable) during the 33,475-token run was 20.8 GiB. These figures predate 0.1.4, which builds the attention mask in less memory (see Longer context for what I measured with it). So the kernel must let the GPU map that much: this machine boots with `amdgpu.gttsize=126976 ttm.pages_limit=32505856`. Don't run other large models next to it.

A session keeps every position of the 9 full-attention layers (23,040 bytes per position, 1.41 GiB at 65,536 positions) and a 256-row ring for each of the 39 sliding-window layers (the window is 128).

### Longer context

The context costs GPU memory twice: the session's rows, and the compute buffer, which grows with it (the full-attention mask of the deepest pass). With 0.1.3, I measured three sizes with `--mmproj`, `--prefill-ubatch 2048` and a long prompt near the limit, keeping 20 GiB free as my rule:

| `--context` | Session | Compute buffer | Long prompt | Prefill (tok/s) | Decode after it (tok/s) | Peak GTT | Lowest MemAvailable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 65,536 | 1.46 GiB | 1.08 GiB | 33,475 tokens | 348.92 | 27.52 | 97,912 MiB | 20.8 GiB |
| 98,304 | 2.16 GiB | 1.45 GiB | 83,789 tokens | 289.23 | 19.78 | 99,014 MiB | 20.5 GiB |
| 131,072 | 2.86 GiB | 1.83 GiB | 108,864 tokens | 262.96 | 24.27 | 100,118 MiB | 19.5 GiB |

So, with 0.1.3, `--context 98304` was the largest size that kept 20 GiB free on 128 GB, and I ran `--context 131072` as an exception to that rule, with nothing else loaded on the machine (19.5 GiB free at the lowest). 262,144 doesn't fit (about 102 GiB, estimated).

Prefill slows down as the prompt grows, because the 9 full-attention layers attend to every earlier position. Each row is a single run at temperature 0 on a different text, and decode depends on how many drafts that text accepts, so don't compare the decode column closely.

0.1.4 builds the mask in F16 only, so its compute buffer is 1 GiB smaller at 131,072. I measured it on Gufo 0.45.0 with the flags I serve with (`--context 131072`, `--mmproj`, `--mtp-gguf`, `--prefill-ubatch 2048`, `--cache-ram-bytes 2147483648`) and prompts of up to 121,760 tokens, in 2 fresh loads with 122,184 and 122,383 MiB free before the load: the compute buffer was 0.83 GiB, peak GTT 99,092 MiB, and the lowest MemAvailable 20,610 and 20,743 MiB. 0.1.3, loaded the same way in the same session, gave 1.83 GiB, 100,116 MiB, and 19,435 and 19,406 MiB.

So with 0.1.4, `--context 131072` kept 20 GiB free in my first runs, with nothing else loaded. The margin was small (130 and 263 MiB above 20 GiB) and follows the memory free before the load, which went from 121,661 to 122,536 MiB across 8 loads that day. It doesn't always hold: in the 4 runs for 0.1.5 below, the lowest free memory with 0.1.4 was 18,291 and 20,582 MiB.

0.1.5 sums attention in F32 (see Releases), which costs prefill time as the prompt grows: on Gufo 0.45.0 with the same flags, 2.6 % at 20,837 tokens and 9.5 % at 121,760 (253.29 against 280.01 tok/s), with the same compute buffer and peak GTT within 43 MiB. The lowest free memory was 18,892 and 19,252 MiB with 0.1.5 in those runs, against 18,291 and 20,582 with 0.1.4: what a load took moved from run to run (100,684 to 103,958 MiB) more than between the versions.

Above 90,961 tokens, Gufo warns that `--cache-ram-bytes 2147483648` can't hold a whole prompt in its RAM cache. Raise it if you want long prompts cached.

## Limits

- With fewer expert slots than experts (`--expert-cache-gib` below 84.3 on `BPW2.5`), decode runs layer by layer and computes the missed experts on the CPU from the memory-mapped GGUF. It works (40 GiB: prefill 344.53 tok/s, decode 9.22 tok/s, 53,569 MiB of GTT), but the per-layer passes and their host syncs cost 35 to 42 ms per token before any expert work, so it can't reach the full speed. MTP is off in that mode.
- In that mode, one 3,772-token prompt prefilled in a single pass picks a different token than llama.cpp at the 3rd step (a near-tie: the two candidates are 0.6 apart in log-probability in llama.cpp). Split into smaller passes, and with every expert in GPU memory, it matches. The cause isn't found yet.
- One session at a time was tested with requests (`--sessions 1`). Gufo checks `--sessions` against the GPU memory left after load: with these settings it refuses more than 20 sessions. On a unified-memory machine that memory is also the system's RAM, so stay well under that number.
- Draft acceptance drops when a request continues a prefix restored from the prompt cache after another conversation (61 % to 67 % against 79 % to 81 % on three 3,800-token prompts), because the NextN layer's window and last hidden row are not part of the cached state; it recovers after 128 new positions. Outputs stay the trunk's samples, but with greedy sampling a cached run can pick the other token of a near-tie (in one case at token 64: 0.05 apart). With `--mtp-draft 0`, cached and fresh runs gave the same tokens on those three prompts (longer prompts can differ, see the next item).
- Answers to long prompts depend on how the prompt is split into prefill passes. One split always gives the same tokens, but another split can change them: with `--prefill-ubatch 2048` against `1024`, fresh greedy runs on prompts of 60,660, 76,388 and 77,425 tokens agreed on only 15, 1 and 3 of their first 128 tokens (mean KL 0.09 to 0.24). A request that continues a prefix from the prompt cache is another split (it prefills from the previous prompt's end): on 12 prompts of 29,812 to 77,425 tokens from one agent session, cached against fresh gave a mean KL of 0.11. Gufo restores the cache exactly (two cached replays of the same 36 prompts were bit-identical), and the trunk shows it with no NextN layer loaded, so it's the extension's arithmetic, and `--mtp-draft 0` doesn't avoid it.
- The cause is in the vendored ggml, which picks its algorithm by pass length on gfx1151. From 512 tokens, the Q6_K attention projections and the dense FFN run through hipBLASLt (F16 inputs and output, F32 sums), and the routed experts run through an F16 WMMA kernel when the pass gives each expert 16 tokens on average (all but the last layer's IQ3_S down projection); shorter passes run ggml's MMQ (8-bit activations). So a short pass differs from layer 0's first projection onward. I measured the rest of this item with the ggml of 1.0.0 and earlier, where MMQ ran the routed experts in every pass and the attention projections up to 256 tokens (about 1 % apart from the longer passes). The routed experts' MMQ (`ggml_mul_mat_id`) gives some token and expert pairs about 1 % different outputs from bit-identical inputs when the other tokens of the call differ: a 2048-token pass whose experts run in two calls of 1,024 tokens matches the 1,024 split bit for bit at position 500, through all 48 layers. I haven't found why yet (pinning its tile width or turning off its fused gate and up kernel didn't change it). From about 1e-4 at layer 1, the difference grows to 26 % to 61 % of the last layer's hidden state at the 6 positions I probed on 60,660 tokens, and to 47 % to 57 % at the 3 I probed on 29,812, and even a 1e-8 difference grew to 31 % through the routing, so only results that are the same bit for bit across splits would keep long answers equal, and whether an answer changes depends on near-ties, not on the prompt length.
- With thinking on, a reply that never writes `</think>` comes back as reasoning only, with empty content (until 0.1.4 it came back as content). And a reply that writes `<think>` again loses that turn's cache: Gufo drops the repeated opener, so the turn renders back without it, and the next request prefills that turn again.
- No audio or video input, though the model has them.

## Diagnostics

Two environment variables of the *prototype* (`proto/`, which reads them itself) turn on diagnostics; the extension compiles them out, so an inherited variable cannot change what the server returns. Both are read once.

- `MIMO_STATS`: every 50 decoded tokens (one token per pass, so with MTP off), log where the time went: attention and router, experts, experts on the CPU, admission waits, and the expert-cache hit rate.
- `MIMO_ROUTE_DIR=DIR`: append every pass's routed experts to `DIR/routes.bin` (int32 records: first position, token count, layer, then 8 expert ids per token), for offline expert-cache simulations. Nothing caps the file: it grows by about 2 KB per decoded token and 48 MiB per 33,475-token prompt.

What the extension does read is `GGML_NO_BACKTRACE=1`, which stops the vendored ggml forking `gdb` into the server when a `GGML_ASSERT` or an uncaught exception ends the process.

## How it works

- Engine (`src/engine.cpp`): with every expert resident, one graph per forward pass, built in a reused arena for decode so HIP graph replay applies. Full-attention layers write keys and values by position (`set_rows`); sliding-window layers attend over a 256-row ring with attention sinks. With every expert resident, the router (sigmoid scores plus a bias, top 8, normalized) runs as ggml's fused top-k kernel on HIP.
- MTP: the NextN layer takes the token embedding and the trunk's last hidden row (`eh_proj` of both, normalized), runs one sliding-window attention layer and a dense FFN, and drafts the next token greedily. The next decode step evaluates the pending token and the draft in one 2-token pass and keeps the draft when it equals the sampled token.
- Gufo runner (`src/runner.cpp`): continuation through Gufo's component cache (the full-attention rows by position; the rings and the last logits as private state), the tokenizer (`src/tokenizer.cpp`, byte-level BPE with the qwen2 pre-tokenizer) and the chat template (`src/chat_template.cpp`, a port of the model's Jinja template).

## Tests

`tests/run_cpu_tests.sh` runs every check that needs no GPU, inside the `gufo-runtime` container. It needs the GGUF's first shard (the other shards next to it), the mmproj, a llama.cpp checkout at `627e27c65c` with a CPU-only build of it (default options), a Gufo git clone with its tags (the tool-call check reads the scanner at `v0.41.0`), the images that `tests/make_vision_images.py` writes, and the vendored ggml built by `tests/build_ggml_cpu.sh` with `GGML_CMAKE_ARGS=-DGGML_LLAMAFILE=ON`:

```sh
python3 tests/make_vision_images.py /tmp/img
podman run --rm --network none --userns keep-id -v "$PWD":/ext -v /path/to/src:/src -v /path/to/model:/model:ro \
  -v /tmp/img:/img:ro -e MTP_GGUF=/model/mtp-MiMo-V2.6-Flash-MOPD-Q8_0.gguf \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:0.41.0 sh -c 'cd /ext &&
  GGML_CMAKE_ARGS=-DGGML_LLAMAFILE=ON tests/build_ggml_cpu.sh /tmp/ggml &&
  tests/run_cpu_tests.sh /model/MiMo-V2.6-Flash-MOPD-BPW2.5-00001-of-00003.gguf \
    /model/mmproj-MiMo-V2.6-Flash-MOPD-BF16.gguf /src/llama.cpp /src/llama.cpp/build-cpu /src/gufo /img /tmp/ggml/ggml/src'
```

What it checks:

- Configuration: the 22 values the engine reads from the GGUF (sizes, per-layer KV heads, sliding-window and expert layers, RoPE bases, value scale, EOS) equal the original `config.json` (XiaomiMiMo/MiMo-V2.6-Flash-MOPD at `a4e75e0`), and the configuration reader refuses other architectures, other routing, misplaced attention sinks, missing experts, a missing output, an EOS outside the vocabulary, and malformed values (NextN layer counts at or above the block count, head sizes whose products overflow, embedding rows past `INT_MAX`, no layer with routed experts). With `MTP_GGUF` set, it also checks that the sidecar's NextN layer has the model file's tensor names and shapes, and that other widths, missing or extra tensors, and a model file without a NextN layer are refused, as `--mtp-gguf` does at load.
- Provider options: the ranges, and `--prefill-ubatch 1` refused while MTP drafting is on (each decode step verifies 2 tokens in one pass).
- Tokenizer: corpus lines and 6 files (code, Markdown, Chinese, Portuguese, whitespace runs) tokenize exactly like llama.cpp's `llama-tokenize`.
- Chat template: 22 conversations (system prompts, multi-turn, reasoning history, thinking on and off, tools, images) render to the same text and tokens as llama.cpp's Jinja engine running the model's template, plus the `<think>` that ends the generation prompt when thinking is on. Five answers (a thought without the opener, with thinking on by default and explicitly, no thought, thinking off, and a repeated opener) split into reasoning and content by the rule Gufo documents for each output state (the check re-implements it), and each one except the repeated opener renders back as history to the exact prompt and answer, in text and tokens, so the next request continues from the live cache.
- Tool calls: calls rendered by the chat template scan back with Gufo's Qwen tool-call scanner into the same names and values, and the tool grammar spells them the same way.
- Images: the image grid for 52,640 image sizes, each under the normal and the low-detail cap, plus 3 extreme sizes (105,283 plans), the image budget against the context, and the vision encoder against llama.cpp's `mtmd` on 6 synthetic images, with and without flash attention, on llama.cpp's ggml and on the vendored one (identical rows).
- Causal mask, on the vendored ggml's CPU backend: the full-attention mask, built in F16 only, has the exact bits of the rule (0 where the key is visible to the query, -inf elsewhere) and the old F32 construction's values on 15 flash-attention calls of 2 to 2,048 queries over 256 to 131,072 keys, and its compute buffer stays under 4 bytes per mask element. CI runs it too.

`tests/make_config_expected.py`, `tests/make_tokenizer_refs.sh` and `tests/make_template_refs.sh` regenerate the references in `tests/data`.

`tests/run_vision_gpu_check.sh` compares the vision encoder on HIP with llama.cpp's `mtmd` on HIP (a HIP llama.cpp build at the same commit, the container started with `/dev/kfd` and `/dev/dri`). The rows are identical.

`tests/run_fattn_gpu_check.sh` builds `tests/fattn_gpu_check.cpp` with `proto/CMakeLists.txt` (the vendored ggml with HIP) and runs one flash-attention call of the full-attention layers' shape on the GPU (F16 keys and values, the causal mask, 512 queries) against a double-precision reference at 4,096, 32,768 and 131,072 keys. Before 0.1.5 the largest error was 1.6e-2, 7.6e-1 and 9.4e-1 (outputs of about 1); now it's under 7e-4.

`tests/run_prefill_kernels_gpu_check.sh` builds `tests/prefill_kernels_gpu_check.cpp` the same way and runs the prefill kernels of `third_party/ggml/src/ggml-cuda/mimo.cu` on the GPU against ggml's CPU backend, on smaller versions of the model's shapes (32 experts): the routed experts in each expert type the kernel reads, with gate, up and swiglu fused and the down projection alone, at 48 to 600 tokens and with every token on the same 8 experts; the Q6_K projections with and without the residual add; and the F32 router. Each of the 56 cases must be within an NMSE of 5e-4 of the CPU (test-backend-ops' limit) and run on the kernel it names: the port above its thresholds, ggml's own kernels below them (ggml's fusion counters, which `mimo.cu` also feeds, tell which ran). The quantized cases measure 1.5e-5 to 9.4e-5 (rounding inputs in [-1, 1) to 8 bits alone gives 1.55e-5, and the CPU does that to the activations), and the router 3.4e-13. With the q2_K kernel reading the wrong scale, its 8 cases on the port failed at 5e-2 to 1.1e-1; with the MoE threshold at 17 tokens per expert instead of 16, the 20 cases at 64 tokens failed because the port didn't run.

The engine itself needs the GPU. `proto/` has a standalone driver (`run.cpp`, built by `proto/CMakeLists.txt` against the vendored ggml with HIP) and the scripts I used to compare it, and Gufo with this extension, with llama.cpp:

- `proto/ref.py` asks a llama.cpp server for a prompt's tokens and its 16 greedy tokens with top-5 log-probabilities.
- `proto/compare.py` compares the driver's output with them.
- `proto/gufo_check.py` sends the same prompt to Gufo's OpenAI-compatible API (temperature 0, `top_logprobs` 5) and compares the answer with them; it fails when the prompt's token count or the first token differs.

## Releases

- 0.1.0 (2026-12-13): first release.
- 0.1.1 (2026-12-15): the reviewer's non-blocking notes. The model sources are pinned and `models.lock.json` records every file's size and SHA-256; the vendored ggml's settings stay out of the CMake cache, so a second extension keeps its own; the diagnostics variables are compiled out of the module; a ggml assert no longer forks `gdb` into the server; and the `--speculative` error names `--mtp-draft`.
- 0.1.2 (2026-12-20): `--prefill-ubatch` defaults to 2048, because the old default of 8192 failed at load. `api_version` gets an upper bound (`>= 0.3.92, < 0.3.123`), because the extension includes an experimental Gufo header, and the README says that agent use needs Gufo 0.44.0.
- 0.1.3 (2026-12-25): `api_version` allows Gufo 0.45.0 (`>= 0.3.92, < 0.3.139`), with no code change. On 0.45.0, greedy output is the same as on 0.44.0, and prefill and decode speed are within 2.4 % of it (means of 4 runs in the same session).
- 0.1.4 (2026-12-27): the full-attention causal mask is built in F16 only, with the same values, so the compute buffer needs 1 GiB less at a 131,072-token context. On Gufo 0.45.0 at that context (with `--mmproj`, `--mtp-gguf` and `--prefill-ubatch 2048`), the compute buffer went from 1.83 to 0.83 GiB and peak GPU memory from 100,116 to 99,092 MiB, and greedy output and its top-20 log-probabilities were the same as 0.1.3's on prompts of 28, 20,837 and 121,760 tokens (2 fresh loads of each version, alternating).
- 0.1.5 (2026-12-27): two fixes. Prompts of tens of thousands of tokens could get garbage from the first token: on RDNA3 the vendored ggml's flash-attention kernel added up the weighted values in F16, and at long context that sum lost most keys. MiMo's head size (192) now sums in F32, as ggml already does for some other sizes. An 84,056-token agent prompt that got garbage now reasons on task, and `tests/fattn_gpu_check.cpp` checks the kernel. The cost is prefill speed at long context: on Gufo 0.45.0, 2.6 % slower at 20,837 tokens, 4.5 % at 33,475 and 9.5 % at 121,760 (2 fresh loads of each version, alternating), and 1.1 % to 5.3 % in model-bench at depths 0 to 32,768. Decode didn't change: model-bench gives -0.33 % to +0.26 % without drafts and -1.90 % to +3.42 % with MTP drafts (one run each), and a short greedy answer on a warm server decoded at 30.91 against 31.14 tok/s. The prompt-cache identity changes too, because Gufo keys `--cache-disk` entries by it and the K and V that 0.1.4 cached came from the old sums (without the change, 0.1.5 restored a 61,440-token prefix that 0.1.4 had written, and its answer changed). So after the upgrade, the first request of each conversation prefills from the start, and 0.1.4's entries stay on disk until Gufo evicts them for space (clear the folder to free it sooner). And with thinking on, the prompt now ends with `<think>`. When the model skipped the opener and still ended its thought with `</think>`, the thought reached the client as content, and the next request couldn't continue from the live cache; now it is reasoning, and the next turn continues from the live cache. Every skip I saw ran on the old kernel, and with the fix and the old prompt MiMo opened the thought itself at 84,056 and 121,760 tokens, so this part is a guard. Greedy answers differ from 0.1.4's only at near-ties, except on a 121,760-token prompt where 0.1.4 wrote its thought into the answer and ran out of tokens, and 0.1.5 reasons and then answers. Tool calls and images pass.
- 1.0.0 (2026-12-28): the code of 0.1.5. [`docs/benchmarks.json`](docs/benchmarks.json) has `model-bench`'s numbers for this version on Gufo 0.45.0, within 2.2 % of 0.1.5's.
- 1.1.0 (2026-12-31): faster prefill, and slightly faster decode. The vendored ggml moves to llama.cpp 627e27c65c. With every expert resident, the router runs as ggml's fused top-k kernel. Prefill passes of 512 tokens or more run their big matmuls through hipBLASLt and, for the routed experts, an F16 WMMA kernel ported from my MiniMax-M3.1-Flash extension. In `model-bench` on Gufo 0.45.0 ([`docs/benchmarks.json`](docs/benchmarks.json)), from depth 0 to 32,768, prefill went from 426.96 .. 303.04 to 674.36 .. 415.31 tok/s (+37.0 % to +57.9 %), and decode from 23.88 .. 21.21 to 24.73 .. 21.94 tok/s (+3.0 % to +3.8 %). With MTP drafts, prefill gains the same, and decode stays within -2.3 % to +1.8 % of 1.0.0. With `--expert-cache-gib 40`, the standalone driver prefilled a 3,772-token prompt at 219.95 against 79.76 tok/s, and decoded at 9.60 against 4.60 tok/s. `--prefill-ubatch` above 2048 now loads (4096 needs about 0.8 GiB more GPU memory). Greedy output still equals llama.cpp's on the three test prompts. The prompt-cache identity is the same, so entries that 1.0.0 wrote with `--cache-disk` still restore (their K and V come from 1.0.0's kernels, which round differently).
- 1.1.1 (2027-01-01): `api_version` allows Gufo 0.46.0 (`>= 0.3.92, < 0.3.155`), with no code change. [`docs/benchmarks.json`](docs/benchmarks.json) has `model-bench`'s numbers for this version on Gufo 0.46.0: from depth 0 to 32,768, prefill 673.79 .. 414.96 tok/s and decode 24.46 .. 21.82 tok/s, within -1.1 % to +0.8 % of 1.1.0's on Gufo 0.45.0, with and without MTP drafts.

## Licenses

MIT (`LICENSE`). Vendored code: ggml and llama.cpp's unicode tables, both MIT (`third_party/*/LICENSE`). The vendored ggml has local changes in `third_party/ggml/src`: the flash-attention change marked `mimo_v26:` in `ggml-cuda/fattn-mma-f16.cuh` (see 0.1.5 in Releases), and the prefill kernels in `ggml-cuda/mimo.cu`, `mimo.cuh` and `mimo-moe.cuh` (ported from my [MiniMax-M3.1-Flash extension](https://github.com/felladrin/minimax-m31-gufo-extension)), called from `ggml-cuda/mm.cu` and `ggml-cuda/fusion.cu`, with hipBLASLt linked in `ggml-hip/CMakeLists.txt`. The vision encoder and image preprocessing (`src/vision*.cpp`) are ported from llama.cpp's `mtmd` (MIT, the ggml authors).

`tests/data/chat_template.jinja` is a copy of the model's template from XiaomiMiMo/MiMo-V2.6-Flash-MOPD (`a4e75e0`), and `tests/data/hf-config-expected.txt` is derived from its `config.json`; the model's card gives its license as MIT, and so are the model weights.
