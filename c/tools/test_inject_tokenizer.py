#!/usr/bin/env python3
"""
c/tools/test_inject_tokenizer.py
Injects the full real Qwen 248,320-vocabulary tokenizer into a target .qwn model.
Streams all existing tensors without re-quantization.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "c" / "tools"))

from qwn_loader import QwnModel
from qwn_convert import write_qwn, DT_BYTES, _read_gguf_tensors


def extract_real_tokenizer() -> bytes:
    shard1 = ROOT / "models" / "Qwen3.8-Flash-Next-UD-Q4_K_XL" / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
    print(f"Extracting full tokenizer from {shard1.name}...")
    tensors, dims = _read_gguf_tensors(str(shard1), "none")
    tok = [t for t in tensors if t["name"] == "__qwn.tokenizer"]
    if not tok:
        raise RuntimeError("No __qwn.tokenizer found in shard 1 GGUF")
    payload = tok[0]["payload"]
    print(f"Extracted tokenizer payload: {len(payload):,} bytes")
    return payload


def inject_tokenizer_into_qwn(src_path: Path, dst_path: Path, real_tok_bytes: bytes):
    print(f"Injecting into {src_path.name} -> {dst_path.name}...")
    m = QwnModel.open(src_path)
    tensors = []

    def make_stream_worker(tensor_obj):
        def write(out):
            out.write(tensor_obj.bytes())
        return write

    for t in m.tensors:
        if t.name == "__qwn.tokenizer":
            tensors.append({
                "name": "__qwn.tokenizer",
                "dtype": DT_BYTES,
                "shape": (len(real_tok_bytes),),
                "payload_size": len(real_tok_bytes),
                "payload": real_tok_bytes,
            })
        else:
            if t.payload_size > 8 * 1024 * 1024:
                tensors.append({
                    "name": t.name,
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "payload_size": t.payload_size,
                    "payload": None,
                    "write_payload": make_stream_worker(t),
                })
            else:
                raw_bytes = t.bytes()
                tensors.append({
                    "name": t.name,
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "payload_size": len(raw_bytes),
                    "payload": raw_bytes,
                })

    size = write_qwn(str(dst_path), tensors, arch_dims=m.arch_dims)
    print(f"Written {dst_path.name}: {size:,} bytes")
    return size


if __name__ == "__main__":
    tok_payload = extract_real_tokenizer()
    src = ROOT / "experiments" / "results" / "4B_hyper_vsq2.qwn"
    dst = ROOT / "experiments" / "results" / "4B_hyper_vsq2_real_tok.qwn"
    inject_tokenizer_into_qwn(src, dst, tok_payload)

