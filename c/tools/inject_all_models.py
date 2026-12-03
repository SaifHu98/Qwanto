#!/usr/bin/env python3
"""
c/tools/inject_all_models.py
Injects the real full 248K Qwen tokenizer into all 4B model variants.
Streams weights safely and creates updated containers atomically.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "c" / "tools"))

from qwn_loader import QwnModel
from qwn_convert import write_qwn, DT_BYTES, _read_gguf_tensors


def main():
    shard1 = ROOT / "models" / "Qwen3.8-Flash-Next-UD-Q4_K_XL" / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
    print(f"Reading real tokenizer from {shard1.name}...")
    tensors, dims = _read_gguf_tensors(str(shard1), "none")
    tok = [t for t in tensors if t["name"] == "__qwn.tokenizer"]
    real_tok_bytes = tok[0]["payload"]
    print(f"Real tokenizer size: {len(real_tok_bytes):,} bytes")

    results_dir = ROOT / "experiments" / "results"
    target_files = [
        "4B_none.qwn",
        "4B_q4_0.qwn",
        "4B_tiny_adaptive.qwn",
        "4B_hyper_vsq2.qwn"
    ]

    for fname in target_files:
        src = results_dir / fname
        if not src.is_file():
            print(f"Skipping {fname} (not found)")
            continue

        print(f"\nProcessing {fname} ({src.stat().st_size:,} bytes)...")
        m = QwnModel.open(src)
        out_tensors = []

        def make_stream_worker(tensor_obj):
            def write(out):
                out.write(tensor_obj.bytes())
            return write

        has_tok = False
        for t in m.tensors:
            if t.name == "__qwn.tokenizer":
                has_tok = True
                out_tensors.append({
                    "name": "__qwn.tokenizer",
                    "dtype": DT_BYTES,
                    "shape": (len(real_tok_bytes),),
                    "payload_size": len(real_tok_bytes),
                    "payload": real_tok_bytes,
                })
            else:
                if t.payload_size > 8 * 1024 * 1024:
                    out_tensors.append({
                        "name": t.name,
                        "dtype": t.dtype,
                        "shape": t.shape,
                        "payload_size": t.payload_size,
                        "payload": None,
                        "write_payload": make_stream_worker(t),
                    })
                else:
                    raw_b = t.bytes()
                    out_tensors.append({
                        "name": t.name,
                        "dtype": t.dtype,
                        "shape": t.shape,
                        "payload_size": len(raw_b),
                        "payload": raw_b,
                    })

        if not has_tok:
            out_tensors.append({
                "name": "__qwn.tokenizer",
                "dtype": DT_BYTES,
                "shape": (len(real_tok_bytes),),
                "payload_size": len(real_tok_bytes),
                "payload": real_tok_bytes,
            })

        tmp_dst = results_dir / (fname + ".tmp")
        size = write_qwn(str(tmp_dst), out_tensors, arch_dims=m.arch_dims)
        m.close()
        import gc
        gc.collect()
        os.replace(tmp_dst, src)
        print(f"Updated {fname} in place ({size:,} bytes).")


if __name__ == "__main__":
    main()
