# MiMo-V2.6-Flash for Gufo (work in progress)

A Gufo 0.41.0 community extension (id `mimo_v26`) that serves Xiaomi MiMo-V2.6-Flash GGUFs (arch `mimo2`),
built like the MiniMax-M3.1-Flash extension: vendored ggml (HIP), provider/probe/runner/engine split,
`extension.json` and `extension.cmake`.

## Layout (planned)
- `src/engine.*`: ggml graphs (hybrid sliding-window/full attention with sinks, sigmoid-routed experts),
  the expert store and the key/value rows per session. Owner: engine side.
- `src/runner.*`, `src/provider.cpp`, `src/probe.*`, `src/config.*`, `src/extension.cpp`: Gufo integration.
- `src/tokenizer*`, `src/chat_template.*`, `src/text_contract.*`, `src/vision*`: front end (BPE with the qwen2
  pre-tokenizer, the chat template, reasoning and tool-call parsing, the vision encoder). Owner: front side.
- `third_party/ggml`: ggml from llama.cpp 1f48d0c2df (MIT). `third_party/llama.cpp`: llama.cpp's unicode tables (MIT).

## License
MIT (`LICENSE`). Vendored code: ggml and llama.cpp's unicode tables, both MIT (`third_party/*/LICENSE`).
