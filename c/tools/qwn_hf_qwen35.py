"""Convert the HF Qwen3.5 checkpoint into Qwanto's native container.

The official HF checkpoint stores the Gated DeltaNet value heads in HF
order (v head 2h, 2h+1 belongs to k head h) and keeps A_log, while the
GGUF/llama.cpp container stores value heads grouped as [16, 2] and A as
-A.  This converter reads the reference BF16 weights directly, so the
engine always receives HF-native order and -A (the convention the
decoder's decay implements).

Usage:
    python c/tools/qwn_hf_qwen35.py <hf_dir> <out.qwn> [--quant q8_0]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwn_convert as Q  # noqa: E402


NAME_MAP = {
    "embed_tokens.weight": "model.embed_tokens.weight",
    "norm.weight": "model.norm.weight",
}
LAYER_MAP = {
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    "mlp.gate_proj.weight": "mlp.gate_proj.weight",
    "mlp.up_proj.weight": "mlp.up_proj.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
    "self_attn.q_proj.weight": "self_attn.q_proj.weight",
    "self_attn.k_proj.weight": "self_attn.k_proj.weight",
    "self_attn.v_proj.weight": "self_attn.v_proj.weight",
    "self_attn.o_proj.weight": "self_attn.o_proj.weight",
    "self_attn.q_norm.weight": "self_attn.q_norm.weight",
    "self_attn.k_norm.weight": "self_attn.k_norm.weight",
    "linear_attn.in_proj_qkv.weight": "self_attn.gdn_qkv.weight",
    "linear_attn.in_proj_z.weight": "self_attn.gdn_gate.weight",
    "linear_attn.in_proj_b.weight": "self_attn.gdn_beta.weight",
    "linear_attn.in_proj_a.weight": "self_attn.gdn_alpha.weight",
    "linear_attn.conv1d.weight": "self_attn.gdn_conv1d.weight",
    "linear_attn.dt_bias": "self_attn.gdn_dt.bias",
    "linear_attn.norm.weight": "self_attn.gdn_norm.weight",
    "linear_attn.out_proj.weight": "self_attn.gdn_out.weight",
    "linear_attn.A_log": "self_attn.gdn_a",
}


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32)


def _to_f32(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").copy()
    if dtype == "BF16":
        return _bf16_to_f32(raw)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    raise ValueError(f"unsupported dtype {dtype}")


def _read_all(meta: dict) -> np.ndarray:
    with meta["path"].open("rb") as f:
        f.seek(meta["offset"])
        raw = f.read(meta["bytes"])
    return _to_f32(raw, meta["dtype"])


def _matrix_writer(meta: dict, quant: str, transform=None):
    rows, cols = meta["shape"][:2]
    chunk_rows = max(1, (16 * 1024 * 1024) // (cols * 2))

    def write(out):
        arr = _read_all(meta).reshape(rows, cols)
        if transform is not None:
            arr = transform(arr)
        for start in range(0, rows, chunk_rows):
            n = min(chunk_rows, rows - start)
            out.write(Q.quantize_matrix_rows(
                np.ascontiguousarray(arr[start:start + n], dtype=np.float32).tobytes(),
                n, cols, quant))
    return write


def _vector_writer(meta: dict, transform=None):
    def write(out):
        arr = _read_all(meta).astype(np.float32)
        if transform is not None:
            arr = transform(arr)
        out.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    return write


def build_tensors(src: Path, quant: str):
    index = src / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        metas = []
        for path in sorted(set(v for k, v in weight_map.items()
                                if k.startswith("model.language_model."))):
            metas.extend(Q._read_safetensors_meta(str(src / path)))
    else:
        metas = list(Q._read_safetensors_meta(str(src)))
    by_name = {m["name"]: m for m in metas}
    tensors = []

    def add(engine_name, meta, transform=None, vector=False):
        if vector or len(meta["shape"]) == 1:
            arr = _read_all(meta).astype(np.float32)
            if transform is not None:
                arr = transform(arr)
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            tensors.append({"name": engine_name, "dtype": Q.DT_F32,
                            "shape": arr.shape, "payload": arr.tobytes()})
            return
        rows, cols = meta["shape"][:2]
        cur = quant if cols >= Q.QUANT_BLOCK_SIZES.get(quant, 32) else "none"
        if cur == "none":
            arr = _read_all(meta).astype(np.float32)
            if transform is not None:
                arr = transform(arr)
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            tensors.append({"name": engine_name, "dtype": Q.DT_F32,
                            "shape": tuple(reversed(arr.shape)),
                            "payload": arr.tobytes()})
            return
        dtype, payload_size = Q._get_quant_dtype_and_size(cur, rows, cols)
        tensors.append({"name": engine_name, "dtype": dtype,
                        "shape": (cols, rows), "payload_size": payload_size,
                        "write_payload": _matrix_writer(meta, cur, transform)})

    zero_centered = {"input_layernorm.weight", "post_attention_layernorm.weight",
                     "self_attn.q_norm.weight", "self_attn.k_norm.weight"}
    for hf_name, meta in by_name.items():
        if hf_name.startswith("model.language_model.layers."):
            parts = hf_name.split(".")
            layer = int(parts[3])
            sub = ".".join(parts[4:])
            if sub not in LAYER_MAP:
                continue
            engine = f"model.layers.{layer}.{LAYER_MAP[sub]}"
            if sub == "linear_attn.A_log":
                add(engine, meta, transform=lambda a: -np.exp(a), vector=True)
            elif sub == "linear_attn.conv1d.weight":
                base = meta["shape"][0]
                add(engine, meta, transform=lambda a: a.reshape(base, -1))
            elif sub in zero_centered:
                # Qwen3.5 RMSNorm stores weights zero-centered: y = x*(1+w).
                add(engine, meta, transform=lambda a: a + 1.0, vector=True)
            elif sub == "linear_attn.dt_bias" or sub.endswith("norm.weight"):
                add(engine, meta, vector=True)
            else:
                add(engine, meta)
        elif hf_name.startswith("model.language_model."):
            sub = hf_name[len("model.language_model."):]
            if sub in NAME_MAP:
                if sub == "norm.weight":
                    add(NAME_MAP[sub], by_name[hf_name],
                        transform=lambda a: a + 1.0, vector=True)
                else:
                    add(NAME_MAP[sub], by_name[hf_name])
    return tensors


def _native_tokenizer(src: Path) -> tuple[bytes, int | None]:
    """Serialize HF tokenizer.json in the pair form consumed by c/tok.h.

    HF stores merges as the strings "left right"; the native loader expects
    a two-element array for each merge.  Added tokens must be retained so
    ChatML markers remain atomic, and the model EOS must come from the
    tokenizer (Qwen3.5 uses <|im_end|> = 248046, not <|endoftext|> = 248044).
    """
    tokenizer = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    model = tokenizer["model"]
    merges = []
    for merge in model.get("merges", []):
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
        if eos_token:
            eos_id = native["model"]["vocab"].get(eos_token)
            if eos_id is None:
                eos_id = next((int(item["id"]) for item in native["added_tokens"]
                               if item.get("content") == eos_token), None)
    except (OSError, ValueError, KeyError):
        pass
    return json.dumps(native, ensure_ascii=False).encode("utf-8"), eos_id


def _pretokenizer_profile(tokenizer: dict) -> dict:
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


def convert(src: str, dst: str, quant: str = "q8_0",
            tokenizer_file: str | None = None) -> int:
    src_path = Path(src)
    cfg = json.loads((src_path / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    rope = text.get("rope_parameters", {})
    head_dim = int(text["head_dim"])
    q_heads = int(text["num_attention_heads"])
    kv_heads = int(text["num_key_value_heads"])
    v_heads = int(text["linear_num_value_heads"])
    v_dim = int(text["linear_value_head_dim"])
    config = {
        "hidden_size": int(text["hidden_size"]),
        "intermediate_size": int(text["intermediate_size"]),
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "q_head_dim": head_dim, "k_head_dim": head_dim, "v_head_dim": head_dim,
        "q_dim": q_heads * head_dim, "k_dim": kv_heads * head_dim,
        "v_dim": kv_heads * head_dim,
        "num_hidden_layers": int(text["num_hidden_layers"]),
        "architecture": "qwen35", "is_qwen35": 1,
        "total_layers": int(text["num_hidden_layers"]),
        "mtp_layers": 0, "mtp_layer_start": 0,
        "n_routed_experts": 0, "num_experts_per_tok": 0, "norm_topk_prob": 1,
        "ssm_inner": 2 * int(text["linear_num_key_heads"]) * int(text["linear_key_head_dim"])
        + v_heads * v_dim,
        "ssm_state": v_dim,
        "ssm_groups": v_heads, "ssm_dt_rank": v_heads,
        "ssm_conv_kernel": int(text["linear_conv_kernel_dim"]),
        "vocab_size": int(text["vocab_size"]),
        "max_position_embeddings": int(text["max_position_embeddings"]),
        "bos_token_id": int(text.get("bos_token_id", -1)),
        "eos_token_id": int(text.get("eos_token_id", -1)),
        "rope_dim": int(head_dim * float(rope.get("partial_rotary_factor", 1.0))),
    }
    tensors = build_tensors(src_path, quant)
    tokens, tokenizer_eos = _native_tokenizer(src_path)
    if tokenizer_eos is not None:
        config["eos_token_id"] = int(tokenizer_eos)
    if tokenizer_file:
        tokens = Path(tokenizer_file).read_bytes()
    tensors.append({"name": "__qwn.config", "dtype": Q.DT_BYTES,
                    "shape": (len(json.dumps(config).encode()),),
                    "payload": json.dumps(config).encode()})
    tensors.append({"name": "__qwn.tokenizer", "dtype": Q.DT_BYTES,
                    "shape": (len(tokens),), "payload": tokens})
    dims = (config["hidden_size"], config["intermediate_size"], q_heads,
            kv_heads, head_dim, config["num_hidden_layers"],
            config["vocab_size"], config["max_position_embeddings"])
    return Q.write_qwn(dst, tensors, arch_dims=dims)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--quant", default="q8_0", choices=("q8_0", "none"))
    ap.add_argument("--tokenizer-file", default=None)
    args = ap.parse_args()
    print(convert(args.src, args.dst, args.quant, args.tokenizer_file))
