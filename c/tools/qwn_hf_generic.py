"""Convert a Hugging Face causal-LM checkpoint into the native QWN container.

Supported source families (explicit, not heuristic at runtime):

* dense decoder checkpoints whose parameter names follow the Llama convention
  (Llama, Qwen2/Qwen2.5, Mistral): ``model.layers.N.self_attn.*`` and
  ``model.layers.N.mlp.*``.  QKV biases and tied embeddings are preserved.
* Granite-MoE checkpoints, whose experts are stored stacked in
  ``block_sparse_moe.input_linear`` / ``output_linear`` and whose router lives
  in ``block_sparse_moe.router.layer``.  Experts are expanded to the engine's
  per-expert descriptor contract.

Granite's scalar multipliers are folded into weights at conversion time.  The
fold is algebraically exact for the forward pass:

* ``attention_multiplier``   -> scale ``q_proj`` by ``m * sqrt(head_dim)``
* ``residual_multiplier``    -> scale ``o_proj`` and expert ``down_proj``
* ``embedding_multiplier``   -> scale ``embed_tokens``
* ``logits_scaling``         -> scale the final norm by
  ``1 / (embedding_multiplier * logits_scaling)``

Every transform is recorded in ``__qwn.config`` under ``conversion_transforms``
so a reader can audit what was applied instead of guessing.

Usage:
    python c/tools/qwn_hf_generic.py <hf_dir> <out.qwn> [--quant q8_0|q4_0|none]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwn_convert as Q  # noqa: E402

DENSE_LAYER_MAP = {
    "input_layernorm.weight": ("input_layernorm.weight", "vector"),
    "post_attention_layernorm.weight": ("post_attention_layernorm.weight", "vector"),
    "self_attn.q_proj.weight": ("self_attn.q_proj.weight", "matrix"),
    "self_attn.k_proj.weight": ("self_attn.k_proj.weight", "matrix"),
    "self_attn.v_proj.weight": ("self_attn.v_proj.weight", "matrix"),
    "self_attn.o_proj.weight": ("self_attn.o_proj.weight", "matrix"),
    "self_attn.q_proj.bias": ("self_attn.q_proj.bias", "vector"),
    "self_attn.k_proj.bias": ("self_attn.k_proj.bias", "vector"),
    "self_attn.v_proj.bias": ("self_attn.v_proj.bias", "vector"),
    "self_attn.o_proj.bias": ("self_attn.o_proj.bias", "vector"),
    "mlp.gate_proj.weight": ("mlp.gate_proj.weight", "matrix"),
    "mlp.up_proj.weight": ("mlp.up_proj.weight", "matrix"),
    "mlp.down_proj.weight": ("mlp.down_proj.weight", "matrix"),
}

# Granite-MoE tensors are converted explicitly, not through DENSE_LAYER_MAP.
GRANITE_EXPERT_PREFIX = "block_sparse_moe"


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    words = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return words.view(np.float32)


def _to_f32(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").copy()
    if dtype == "BF16":
        return _bf16_to_f32(raw)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    raise ValueError(f"unsupported safetensors dtype {dtype}")


def _read_meta(meta: dict) -> np.ndarray:
    with meta["path"].open("rb") as stream:
        stream.seek(meta["offset"])
        raw = stream.read(meta["bytes"])
    if len(raw) != meta["bytes"]:
        raise ValueError(f"truncated safetensors payload: {meta['name']}")
    return _to_f32(raw, meta["dtype"]).reshape(meta["shape"])


def _add_matrix(tensors: list[dict], name: str, arr: np.ndarray,
                quant: str) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name}: expected a matrix, got shape {arr.shape}")
    rows, cols = arr.shape
    mode = quant if quant != "none" and cols >= Q.QUANT_BLOCK_SIZES.get(quant, 32) else "none"
    if mode == "none":
        tensors.append({"name": name, "dtype": Q.DT_F32,
                        "shape": (cols, rows), "payload": arr.tobytes()})
        return
    dtype, payload_size = Q._get_quant_dtype_and_size(mode, rows, cols)
    payload = Q.quantize_matrix_rows(arr.tobytes(), rows, cols, mode)
    if len(payload) != payload_size:
        raise ValueError(f"{name}: quantized size {len(payload)} != {payload_size}")
    tensors.append({"name": name, "dtype": dtype, "shape": (cols, rows),
                    "payload_size": payload_size, "payload": payload})


def _add_vector(tensors: list[dict], name: str, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    tensors.append({"name": name, "dtype": Q.DT_F32,
                    "shape": (arr.size,), "payload": arr.tobytes()})


def _native_tokenizer(src: Path) -> tuple[bytes, int | None]:
    """Serialize HF tokenizer.json into the pair form consumed by ``c/tok.h``."""
    tokenizer = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    model = tokenizer["model"]
    if str(model.get("type", "")).upper() != "BPE":
        raise ValueError(f"unsupported tokenizer model: {model.get('type')!r}")
    merges = []
    for merge in model.get("merges", []):
        if isinstance(merge, (list, tuple)):
            if len(merge) != 2:
                raise ValueError(f"unsupported merge entry: {merge!r}")
            merges.append([str(merge[0]), str(merge[1])])
        else:
            parts = str(merge).split(" ", 1)
            if len(parts) != 2:
                raise ValueError(f"unsupported merge entry: {merge!r}")
            merges.append(parts)
    native = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": model["vocab"], "merges": merges},
        "added_tokens": tokenizer.get("added_tokens", []),
        "pre_tokenizer": _pretokenizer_profile(tokenizer),
    }
    eos_id = None
    try:
        tok_cfg = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8"))
        eos_token = tok_cfg.get("eos_token")
        if isinstance(eos_token, dict):
            eos_token = eos_token.get("content")
        if eos_token:
            eos_id = native["model"]["vocab"].get(eos_token)
            if eos_id is None:
                eos_id = next((int(item["id"]) for item in native["added_tokens"]
                               if item.get("content") == eos_token), None)
    except (OSError, ValueError, KeyError):
        pass
    return json.dumps(native, ensure_ascii=False).encode("utf-8"), eos_id


def _pretokenizer_profile(tokenizer: dict) -> dict:
    """Describe the tokenizer's real split rules for the native encoder.

    ``c/tok.h`` cannot execute a regex, so conversion records which of the
    three shipped families applies.  Guessing from the vocab would silently
    mis-tokenize code and combining marks.
    """
    pre = tokenizer.get("pre_tokenizer") or {}
    items = pre.get("pretokenizers", [pre]) if pre.get("type") == "Sequence" else [pre]
    regex = ""
    digits = False
    bytelevel = False
    for item in items:
        kind = item.get("type")
        if kind == "Split":
            regex = str((item.get("pattern") or {}).get("Regex", ""))
        elif kind == "Digits":
            digits = bool(item.get("individual_digits"))
        elif kind == "ByteLevel":
            bytelevel = bool(item.get("use_regex", True))
    if regex:
        mode = "qwen35" if "\\p{M}" in regex else "qwen2"
    elif bytelevel:
        mode = "gpt2"
    else:
        mode = "qwen35"
    normalizer = tokenizer.get("normalizer") or {}
    return {"mode": mode, "individual_digits": digits,
            "normalizer": normalizer.get("type")}


def _scalar(value, default=0):
    if isinstance(value, list):
        return value[0] if value else default
    return default if value is None else value


def _base_config(cfg: dict) -> tuple[dict, dict]:
    text = dict(cfg.get("text_config", cfg))
    hidden = int(text["hidden_size"])
    heads = int(text["num_attention_heads"])
    kv_heads = int(text.get("num_key_value_heads", heads))
    head_dim = int(text.get("head_dim") or hidden // heads)
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    partial = float(text.get("partial_rotary_factor",
                             rope.get("partial_rotary_factor", 1.0)))
    layers = int(text["num_hidden_layers"])
    return text, {
        "hidden_size": hidden,
        "intermediate_size": int(text["intermediate_size"]),
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "q_head_dim": head_dim,
        "k_head_dim": head_dim,
        "v_head_dim": head_dim,
        "num_hidden_layers": layers,
        "total_layers": layers,
        "mtp_layers": 0,
        "mtp_layer_start": layers,
        "vocab_size": int(text["vocab_size"]),
        "max_position_embeddings": int(text.get("max_position_embeddings", 4096)),
        "bos_token_id": int(_scalar(text.get("bos_token_id"), -1)),
        "eos_token_id": int(_scalar(text.get("eos_token_id"), -1)),
        "rms_norm_eps": float(text.get("rms_norm_eps") or 1e-5),
        "rope_theta": float(text.get("rope_theta", 10000.0)),
        "rope_dim": int(head_dim * partial),
        "tie_word_embeddings": int(bool(text.get("tie_word_embeddings", False))),
        "is_qwen35": 0,
        "n_routed_experts": 0,
        "num_experts_per_tok": 0,
        "norm_topk_prob": 1,
    }


def _build_dense(by_name: dict, config: dict, tensors: list[dict],
                 quant: str) -> None:
    embed = by_name.get("model.embed_tokens.weight")
    if embed is None:
        raise ValueError("checkpoint has no model.embed_tokens.weight")
    _add_matrix(tensors, "model.embed_tokens.weight", _read_meta(embed), quant)
    norm = by_name.get("model.norm.weight")
    if norm is None:
        raise ValueError("checkpoint has no model.norm.weight")
    _add_vector(tensors, "model.norm.weight", _read_meta(norm))
    head = by_name.get("lm_head.weight")
    if head is not None and not config["tie_word_embeddings"]:
        _add_matrix(tensors, "lm_head.weight", _read_meta(head), quant)

    layers = config["num_hidden_layers"]
    found_layers = set()
    for hf_name, meta in by_name.items():
        if not hf_name.startswith("model.layers."):
            continue
        parts = hf_name.split(".")
        if len(parts) < 4:
            continue
        layer = int(parts[2])
        sub = ".".join(parts[3:])
        if sub not in DENSE_LAYER_MAP:
            continue
        engine_sub, kind = DENSE_LAYER_MAP[sub]
        found_layers.add(layer)
        arr = _read_meta(meta)
        name = f"model.layers.{layer}.{engine_sub}"
        if kind == "vector":
            _add_vector(tensors, name, arr)
        else:
            _add_matrix(tensors, name, arr, quant)

    missing = [layer for layer in range(layers) if layer not in found_layers]
    if missing:
        raise ValueError(f"missing dense layer tensors for layers {missing[:8]}")
    config["architecture"] = "dense_llama_qwen_mistral"
    config["conversion_transforms"] = []


def _build_granite_moe(by_name: dict, cfg: dict, config: dict,
                       tensors: list[dict], quant: str) -> None:
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    head_dim = config["head_dim"]
    residual = float(cfg.get("residual_multiplier", 1.0))
    embedding = float(cfg.get("embedding_multiplier", 1.0))
    logits_scaling = float(cfg.get("logits_scaling", 1.0))
    attn_multiplier = float(cfg.get("attention_multiplier", 1.0 / (head_dim ** 0.5)))

    embed = by_name.get("model.embed_tokens.weight")
    if embed is None:
        raise ValueError("checkpoint has no model.embed_tokens.weight")
    _add_matrix(tensors, "model.embed_tokens.weight",
                _read_meta(embed) * embedding, quant)

    norm = by_name.get("model.norm.weight")
    if norm is None:
        raise ValueError("checkpoint has no model.norm.weight")
    rescued_logits = 1.0 / (embedding * logits_scaling)
    _add_vector(tensors, "model.norm.weight", _read_meta(norm) * rescued_logits)

    q_scale = attn_multiplier * (head_dim ** 0.5)
    layers = config["num_hidden_layers"]
    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        input_norm = by_name.get(prefix + "input_layernorm.weight")
        post_norm = by_name.get(prefix + "post_attention_layernorm.weight")
        q = by_name.get(prefix + "self_attn.q_proj.weight")
        k = by_name.get(prefix + "self_attn.k_proj.weight")
        v = by_name.get(prefix + "self_attn.v_proj.weight")
        o = by_name.get(prefix + "self_attn.o_proj.weight")
        stacked_in = by_name.get(prefix + GRANITE_EXPERT_PREFIX + ".input_linear.weight")
        stacked_out = by_name.get(prefix + GRANITE_EXPERT_PREFIX + ".output_linear.weight")
        router = by_name.get(prefix + GRANITE_EXPERT_PREFIX + ".router.layer.weight")
        required = (input_norm, post_norm, q, k, v, o, stacked_in, stacked_out, router)
        if any(item is None for item in required):
            raise ValueError(f"layer {layer}: incomplete Granite-MoE tensor set")

        _add_vector(tensors, prefix + "input_layernorm.weight", _read_meta(input_norm))
        _add_vector(tensors, prefix + "post_attention_layernorm.weight",
                    _read_meta(post_norm))
        _add_matrix(tensors, prefix + "self_attn.q_proj.weight",
                    _read_meta(q) * q_scale, quant)
        _add_matrix(tensors, prefix + "self_attn.k_proj.weight", _read_meta(k), quant)
        _add_matrix(tensors, prefix + "self_attn.v_proj.weight", _read_meta(v), quant)
        _add_matrix(tensors, prefix + "self_attn.o_proj.weight",
                    _read_meta(o) * residual, quant)

        stacked_in_arr = _read_meta(stacked_in)
        stacked_out_arr = _read_meta(stacked_out)
        router_arr = _read_meta(router)
        experts, fused, in_hidden = stacked_in_arr.shape
        out_experts, out_hidden, intermediate = stacked_out_arr.shape
        if fused != 2 * intermediate or in_hidden != hidden or out_hidden != hidden:
            raise ValueError(f"layer {layer}: incompatible stacked expert shapes")
        if experts != out_experts or router_arr.shape != (experts, hidden):
            raise ValueError(f"layer {layer}: router/expert count mismatch")
        for expert in range(experts):
            gate = stacked_in_arr[expert, :intermediate, :]
            up = stacked_in_arr[expert, intermediate:, :]
            down = stacked_out_arr[expert] * residual
            base = f"{prefix}mlp.experts.{expert}."
            _add_matrix(tensors, base + "gate_proj.weight", gate, quant)
            _add_matrix(tensors, base + "up_proj.weight", up, quant)
            _add_matrix(tensors, base + "down_proj.weight", down, quant)
        # The router stays F32: rounding it can change the selected experts,
        # which is a discrete error the logits comparison must not hide.
        _add_matrix(tensors, prefix + "mlp.gate.weight", router_arr, "none")

    config["architecture"] = "granite_moe"
    config["n_routed_experts"] = int(cfg.get("num_local_experts", 32))
    config["num_experts_per_tok"] = int(cfg.get("num_experts_per_tok", 8))
    config["norm_topk_prob"] = 1
    config["is_qwen35"] = 0
    config["conversion_transforms"] = [
        f"q_proj *= {q_scale!r} (attention_multiplier * sqrt(head_dim))",
        f"o_proj *= {residual!r} (residual_multiplier)",
        f"expert down_proj *= {residual!r} (residual_multiplier)",
        f"embed_tokens *= {embedding!r} (embedding_multiplier)",
        f"final norm *= {rescued_logits!r} "
        f"(1 / (embedding_multiplier * logits_scaling))",
    ]


def convert(src: str, dst: str, quant: str = "q8_0") -> int:
    src_path = Path(src)
    cfg = json.loads((src_path / "config.json").read_text(encoding="utf-8"))
    text, config = _base_config(cfg)
    arch = " ".join(str(item) for item in cfg.get("architectures", [])) + " " + \
        str(cfg.get("model_type", ""))
    metas = list(Q._read_safetensors_meta(str(src_path)))
    by_name = {meta["name"]: meta for meta in metas}
    if not by_name:
        raise ValueError("no safetensors tensors found")
    tensors: list[dict] = []

    lower = arch.lower()
    if "granitemoe" in lower:
        _build_granite_moe(by_name, text, config, tensors, quant)
        arch_code = 2
    elif "forcausallm" in lower or "llama" in lower or "qwen2" in lower or "mistral" in lower:
        _build_dense(by_name, config, tensors, quant)
        arch_code = 1
    else:
        raise ValueError(f"unsupported architecture metadata: {arch!r}")

    tokens, tokenizer_eos = _native_tokenizer(src_path)
    if tokenizer_eos is not None:
        config["eos_token_id"] = int(tokenizer_eos)
    tensors.append({"name": "__qwn.config", "dtype": Q.DT_BYTES,
                    "shape": (len(json.dumps(config).encode()),),
                    "payload": json.dumps(config).encode()})
    tensors.append({"name": "__qwn.tokenizer", "dtype": Q.DT_BYTES,
                    "shape": (len(tokens),), "payload": tokens})
    dims = (config["hidden_size"], config["intermediate_size"],
            config["num_attention_heads"], config["num_key_value_heads"],
            config["head_dim"], config["num_hidden_layers"],
            config["vocab_size"], config["max_position_embeddings"])
    return Q.write_qwn(dst, tensors, arch_dims=dims, arch_code=arch_code)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--quant", default="q8_0",
                        choices=("q8_0", "q4_0", "none"))
    args = parser.parse_args()
    print(convert(args.src, args.dst, args.quant))
