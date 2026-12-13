#!/usr/bin/env python3
"""Write tests/data/hf-config-expected.txt from the original config.json
(XiaomiMiMo/MiMo-V2.6-Flash-MOPD at a4e75e0c97f418be3bca40d6371c3a09638c0b94): the values config_check.cpp
must read from the GGUF, in its print format (%g for floats).
Usage: make_config_expected.py CONFIG_JSON > tests/data/hf-config-expected.txt"""
import json
import sys

c = json.load(open(sys.argv[1]))
swa = c["hybrid_layer_pattern"]  # 1: sliding-window layer
rows = [
    ("n_layer", c["num_hidden_layers"]),
    ("n_nextn", c["num_nextn_predict_layers"]),
    ("n_embd", c["hidden_size"]),
    ("n_head", c["num_attention_heads"]),
    ("head_k", c["head_dim"]),
    ("head_v", c["v_head_dim"]),
    # llama.cpp's converter: int(head_dim * partial_rotary_factor)
    ("n_rot", int(c["head_dim"] * c["partial_rotary_factor"])),
    ("n_ff", c["intermediate_size"]),
    ("n_ff_exp", c["moe_intermediate_size"]),
    ("n_expert", c["n_routed_experts"]),
    ("n_expert_used", c["num_experts_per_tok"]),
    ("n_vocab", c["vocab_size"]),
    ("n_swa", c["sliding_window"]),
    ("rms_eps", "%g" % c["layernorm_epsilon"]),
    ("rope_base", "%g" % c["rope_theta"]),
    ("rope_base_swa", "%g" % c["swa_rope_theta"]),
    ("v_scale", "%g" % c["attention_value_scale"]),
    ("eos", c["eos_token_id"]),
    ("swa", "".join(str(x) for x in swa)),
    ("n_head_kv", ",".join(str(c["swa_num_key_value_heads"] if x else c["num_key_value_heads"]) for x in swa)),
    ("moe", "".join(str(x) for x in c["moe_layer_freq"])),
    ("mtp", int(c["num_nextn_predict_layers"] > 0)),
]
assert c["scoring_func"] == "sigmoid" and c["n_group"] == 1 and c["norm_topk_prob"]
assert c["add_swa_attention_sink_bias"] and not c["add_full_attention_sink_bias"]
for k, v in rows:
    print(f"{k} {v}")
