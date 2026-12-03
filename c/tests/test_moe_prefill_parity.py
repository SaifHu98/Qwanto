"""End-to-end parity for grouped routed-MoE prefill.

The fixture is a deliberately minimal QWN model with one MoE-only layer (no
attention tensors) so the test isolates the routed FFN.  ``PREFILL_IDS`` is run
once with batching disabled and once with a 64-token batch; the emitted logits
and cache state must match.  Router, expert and lm-head matrices are Q8_0, so
the batched run exercises the chunked Q8_0 projection kernel rather than the
per-token fallback.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
C_DIR = HERE.parent
sys.path.insert(0, str(C_DIR / "tools"))

from qwn_convert import (DT_BYTES, DT_F32, DT_Q8_0,  # noqa: E402
                         quantize_q8_0_rows, write_qwn)


D = 32
INTERMEDIATE = 32
EXPERTS = 4
TOPK = 2
VOCAB = 32
LAYERS = 1
HEADS = 1
KV_HEADS = 1
HEAD_DIM = 32
MAX_CTX = 64


def _f32(name: str, in_dim: int, out_dim: int, rows: list[list[float]]):
    """Encode an output-major [out_dim][in_dim] matrix as QWN F32."""
    assert len(rows) == out_dim
    flat = [value for row in rows for value in row]
    assert len(flat) == in_dim * out_dim
    return {
        "name": name,
        "dtype": DT_F32,
        "shape": (in_dim, out_dim),
        "payload": struct.pack(f"<{len(flat)}f", *flat),
    }


def _q8(name: str, in_dim: int, out_dim: int, rows: list[list[float]]):
    """Encode an output-major [out_dim][in_dim] matrix as Q8_0."""
    assert len(rows) == out_dim
    flat = [value for row in rows for value in row]
    assert len(flat) == in_dim * out_dim
    payload = quantize_q8_0_rows(
        struct.pack(f"<{len(flat)}f", *flat), out_dim, in_dim)
    return {
        "name": name,
        "dtype": DT_Q8_0,
        "shape": (in_dim, out_dim),
        "payload": payload,
    }


def _vector(name: str, values: list[float]):
    return {
        "name": name,
        "dtype": DT_F32,
        "shape": (len(values),),
        "payload": struct.pack(f"<{len(values)}f", *values),
    }


def _bytes(name: str, payload: bytes):
    return {
        "name": name,
        "dtype": DT_BYTES,
        "shape": (len(payload),),
        "payload": payload,
    }


def _matrix(rng: random.Random, in_dim: int, out_dim: int) -> list[list[float]]:
    return [[rng.uniform(-0.35, 0.35) for _ in range(in_dim)]
            for _ in range(out_dim)]


def _build_tiny_moe_model(path: Path) -> None:
    rng = random.Random(0xC0FFEE)
    tensors = []

    embed = [[rng.uniform(-0.5, 0.5) for _ in range(D)] for _ in range(VOCAB)]
    tensors.append(_f32("model.embed_tokens.weight", D, VOCAB, embed))
    tensors.append(_q8("lm_head.weight", D, VOCAB,
                       [[rng.uniform(-0.4, 0.4) for _ in range(D)]
                        for _ in range(VOCAB)]))
    tensors.append(_vector("model.norm.weight", [1.0] * D))
    tensors.append(_vector("model.layers.0.input_layernorm.weight", [1.0] * D))
    tensors.append(_vector("model.layers.0.post_attention_layernorm.weight", [1.0] * D))

    # Router scores are deliberately uneven so different tokens select different
    # expert pairs, including non-adjacent top-k slots.
    router = [[rng.uniform(-1.2, 1.2) for _ in range(D)] for _ in range(EXPERTS)]
    tensors.append(_q8("model.layers.0.mlp.gate.weight", D, EXPERTS, router))
    for expert in range(EXPERTS):
        tensors.append(_q8(
            f"model.layers.0.mlp.experts.{expert}.gate_proj.weight",
            D, INTERMEDIATE, _matrix(rng, D, INTERMEDIATE)))
        tensors.append(_q8(
            f"model.layers.0.mlp.experts.{expert}.up_proj.weight",
            D, INTERMEDIATE, _matrix(rng, D, INTERMEDIATE)))
        tensors.append(_q8(
            f"model.layers.0.mlp.experts.{expert}.down_proj.weight",
            INTERMEDIATE, D, _matrix(rng, INTERMEDIATE, D)))

    config = {
        "hidden_size": D,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "max_position_embeddings": MAX_CTX,
        "num_experts_per_tok": TOPK,
        "norm_topk_prob": 1,
        "n_routed_experts": EXPERTS,
    }
    tensors.append(_bytes("__qwn.config", json.dumps(config).encode("utf-8")))

    tokenizer = {
        "model": {
            "type": "BPE",
            "vocab": {f"<t{i}>": i for i in range(VOCAB)},
            "merges": [],
        },
        "added_tokens": [],
    }
    tensors.append(_bytes("__qwn.tokenizer", json.dumps(tokenizer).encode("utf-8")))

    write_qwn(str(path), tensors,
              arch_dims=(D, INTERMEDIATE, HEADS, KV_HEADS, HEAD_DIM,
                         LAYERS, VOCAB, MAX_CTX))
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    Path(str(path) + ".manifest.json").write_text(
        json.dumps({"output_sha256": digest}) + "\n", encoding="utf-8"
    )


def _topk_indices(values: list[float], k: int) -> list[int]:
    return sorted(range(len(values)), key=lambda i: (-values[i], i))[:k]


def _run_prefill(exe: Path, model: Path, batch: int,
                 kernel: str = "auto") -> tuple[list[float], str, str, dict[str, str]]:
    cmd = [str(exe), str(model), "--serve", "--backend", "cpu",
           "--kv-cache", "fp16", "--prefill-batch", str(batch)]
    if kernel != "auto":
        cmd += ["--kernel", kernel]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdin is not None
        proc.stdin.write("PREFILL_IDS 8 1\n")
        proc.stdin.flush()
        logits: list[float] | None = None
        state = ""
        mode = ""
        fields: dict[str, str] = {}
        deadline = time.monotonic() + 30.0
        assert proc.stdout is not None
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line.startswith("PREFILL_DONE "):
                for field in line.split()[1:]:
                    if "=" in field:
                        key, value = field.split("=", 1)
                        fields[key] = value
                mode = fields.get("mode", "")
            elif line.startswith("LOGITS "):
                count = int(line.split()[1])
                logits = [float(proc.stdout.readline()) for _ in range(count)]
            elif line.startswith("STATE "):
                state = line
                break
            elif line.startswith("ERROR"):
                raise AssertionError(f"qwnrun error for batch={batch}: {line}")
        if logits is None:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(
                f"no LOGITS for batch={batch}; state={state!r}; stderr tail={stderr[-2000:]}")
        return logits, state, mode, fields
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)



class TestMoePrefillParity(unittest.TestCase):
    def test_grouped_prefill_matches_per_token(self):
        exe = Path(os.environ.get("QWNRUN_BIN", str(C_DIR / "qwnrun.exe")))
        if not exe.exists():
            self.skipTest(f"qwnrun binary not found at {exe}")
        with tempfile.TemporaryDirectory(prefix="qwn_moe_parity_") as tmp:
            model = Path(tmp) / "tiny_moe.qwn"
            _build_tiny_moe_model(model)
            ref_logits, ref_state, ref_mode, ref_fields = _run_prefill(exe, model, 0)
            batch_logits, batch_state, batch_mode, batch_fields = _run_prefill(exe, model, 64)
        if "moe_calls" not in ref_fields and "moe_calls" not in batch_fields:
            self.skipTest("qwnrun binary predates grouped MoE metrics; rebuild it to run this test")
        self.assertEqual(ref_mode, "off")
        self.assertEqual(batch_mode, "q8-chunk")
        self.assertEqual(ref_fields.get("moe_calls"), "0")
        self.assertEqual(batch_fields.get("moe_calls"), "1")
        self.assertEqual(batch_fields.get("moe_tokens"), "8")
        self.assertGreater(int(batch_fields.get("moe_experts", "0")), 0)
        self.assertEqual(ref_state, batch_state)
        self.assertEqual(ref_logits, batch_logits)
        self.assertTrue(all(math.isfinite(v) for v in ref_logits))

    def test_vnni_preserves_moe_topk_and_logits(self):
        """VNNI is opt-in; grouped prefill must keep the same routed top-k.

        This is a stability fixture, not a proof that every model's routing is
        unchanged.  The C GEMV test checks the per-block numeric contract; this
        checks the end-to-end router/head consequence.
        """
        exe = Path(os.environ.get("QWNRUN_BIN", str(C_DIR / "qwnrun.exe")))
        if not exe.exists():
            self.skipTest(f"qwnrun binary not found at {exe}")
        with tempfile.TemporaryDirectory(prefix="qwn_moe_vnni_") as tmp:
            model = Path(tmp) / "tiny_moe.qwn"
            _build_tiny_moe_model(model)
            ref_logits, _, _, ref_fields = _run_prefill(
                exe, model, 64, kernel="avx2")
            try:
                vnni_logits, _, _, vnni_fields = _run_prefill(
                    exe, model, 64, kernel="vnni")
            except AssertionError as exc:
                if "VNNI" in str(exc) or "kernel" in str(exc).lower():
                    self.skipTest(f"host cannot run the VNNI kernel: {exc}")
                raise
        if "moe_hash" not in ref_fields or "moe_hash" not in vnni_fields:
            self.skipTest("qwnrun binary predates the MoE top-k hash metric")
        self.assertEqual(ref_fields.get("moe_calls"), "1")
        self.assertEqual(vnni_fields.get("moe_calls"), "1")
        self.assertEqual(ref_fields.get("moe_hash"), vnni_fields.get("moe_hash"))
        self.assertEqual(_topk_indices(ref_logits, 1), _topk_indices(vnni_logits, 1))
        self.assertEqual(set(_topk_indices(ref_logits, 4)),
                         set(_topk_indices(vnni_logits, 4)))
        self.assertTrue(all(math.isfinite(v) for v in vnni_logits))


if __name__ == "__main__":
    unittest.main()
