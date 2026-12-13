#!/usr/bin/env python3
"""Greedy tokens and top-5 log-probabilities through an OpenAI-compatible API (Gufo serving this extension),
compared with llama.cpp references from ref.py.

Usage: gufo_check.py BASE_URL MODEL_FIRST_SHARD PREFIX...
  PREFIX: ref.py's OUT_PREFIX (PREFIX.tokens and PREFIX.ref.json). The user message is decoded from PREFIX.tokens
  with the GGUF's vocabulary, sent as a chat request (temperature 0, top_logprobs 5), and the returned pieces are
  compared with the reference ids. MODEL (default MiMo-V2.6-Flash) names the served model. The raw response goes
  to PREFIX.gufo.json. Exit status 1 when a prompt's token count or first token differs.
"""
import json
import os
import struct
import sys
import urllib.request


def gguf_vocab(path):
    """tokenizer.ggml.tokens and tokenizer.ggml.token_type from a GGUF header (format: ggml docs/gguf.md)."""
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    rs = lambda: f.read(rd("Q")).decode("utf-8", "surrogateescape")
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(t):
        if t == 8:
            return rs()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [value(et) for _ in range(n)]
        return rd(scalar[t])

    if f.read(4) != b"GGUF":
        raise SystemExit(f"{path}: not a GGUF file")
    rd("I")  # version
    rd("Q")  # tensor count
    out = {}
    for _ in range(rd("Q")):
        k = rs()
        v = value(rd("I"))
        if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type"):
            out[k] = v
            if len(out) == 2:
                return out["tokenizer.ggml.tokens"], out["tokenizer.ggml.token_type"]
    raise SystemExit(f"{path}: no tokenizer.ggml.tokens / token_type")


if len(sys.argv) < 4:
    raise SystemExit(__doc__)
base, model_path, prefixes = sys.argv[1], sys.argv[2], sys.argv[3:]
tokens, types = gguf_vocab(model_path)
# byte-level BPE: GPT-2's byte-to-unicode table, reversed
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n)
        n += 1
dec = {chr(c): b for b, c in zip(bs, cs)}


def piece(i):  # token type 1 is a normal (byte-encoded) token; others are literal text
    t = tokens[i]
    return t.encode() if types[i] != 1 else bytes(dec[c] for c in t)


op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ok = True
for prefix in prefixes:
    name = os.path.basename(prefix)
    ref = json.load(open(prefix + ".ref.json"))
    ids = [int(x) for x in open(prefix + ".tokens").read().split()]
    text = b"".join(piece(i) for i in ids).decode()
    a = text.index("<|im_start|>user\n") + len("<|im_start|>user\n")
    b = text.rindex("<|im_end|><|im_start|>assistant\n")
    body = {"model": os.environ.get("MODEL", "MiMo-V2.6-Flash"), "max_tokens": len(ref["steps"]), "temperature": 0,
            "cache_prompt": False, "logprobs": True, "top_logprobs": 5,
            "messages": [{"role": "user", "content": text[a:b]}]}
    r = json.load(op.open(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                                 {"Content-Type": "application/json"}), timeout=7200))
    json.dump(r, open(prefix + ".gufo.json", "w"), indent=1)
    got = r["choices"][0].get("logprobs", {}).get("content") or []
    usage = r.get("usage", {})
    agree, diffs = 0, []
    for i, (g, s) in enumerate(zip(got, ref["steps"])):
        want = piece(s["token"]).decode("utf-8", "replace")
        if g["token"] != want:
            alt = {t["token"]: t["logprob"] for t in g.get("top_logprobs", [])}
            reftop = {piece(t).decode("utf-8", "replace"): lp for t, lp in s["top"]}
            print(f"{name}: diverges at step {i}: got {g['token']!r} {g['logprob']:.4f} (ref gives it "
                  f"{reftop.get(g['token'])}), ref {want!r} {s['top'][0][1]:.4f} (got gives it {alt.get(want)})")
            break
        agree += 1
        diffs.append(abs(g["logprob"] - s["top"][0][1]))
    print(f"{name}: prompt {usage.get('prompt_tokens')} tokens (ref {ref['n_prompt']}); agree on {agree}/"
          f"{min(len(got), len(ref['steps']))}; |dlogprob| mean {sum(diffs) / max(1, len(diffs)):.4f} "
          f"max {max(diffs, default=0):.4f}")
    ok &= agree > 0 and usage.get("prompt_tokens") == ref["n_prompt"]
sys.exit(0 if ok else 1)
