"""Regression gate for the routed-MoE closure evidence.

The JSON is produced by ``experiments/qwn_moe_closure.py`` from a real Granite
checkpoint and the traced native prefill.  These assertions separate three
claims that must not be conflated:

* the fp32 router reproduces top-k exactly on the same native input;
* the bf16 reference differs only at measured near-ties;
* expert and dispatch/combine math holds once the input is identical.

The test skips when the evidence or the traced binary is absent, so it does not
invent a pass on a machine without the model.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "experiments/results/moe_closure.json"
CUDA_ROUTER_EVIDENCE = ROOT / "experiments/results/granite_cuda_f32_router_telemetry.json"


class MoeClosureEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not EVIDENCE.is_file():
            raise unittest.SkipTest(f"missing {EVIDENCE}")
        cls.doc = json.loads(EVIDENCE.read_text(encoding="utf-8"))

    def test_f32_router_is_exact_on_native_input(self):
        row = self.doc["router_on_native_input_f32"]
        self.assertEqual(row["topk_mismatches"], 0)
        self.assertGreaterEqual(row["min_cosine"], 0.9999)
        self.assertLessEqual(row["max_abs"], 1e-5)

    def test_bf16_reference_gap_is_pinned_not_hidden(self):
        """The bf16 whole-run reference is not claimed as a full match.

        On the native input the router already differs at bf16 near-ties; the
        full-run reference additionally drifts through earlier layers.  The
        seven wider-margin rows below are the measured consequence, not a
        pass.  A change in their count or input drift must be reviewed.
        """
        row = self.doc["router_on_native_input"]
        self.assertLessEqual(row["max_tie_margin"], 0.01)
        self.assertGreater(row["topk_mismatches"], 0)
        wide = self.doc["non_near_tie_mismatches"]
        self.assertEqual(len(wide), 7)
        for mismatch in wide:
            self.assertFalse(mismatch["near_tie"], mismatch)
            self.assertLessEqual(mismatch["margin"], 0.15, mismatch)
        self.assertLessEqual(self.doc["input"]["min_cosine"], 0.95)

    def test_expert_and_dispatch_math_from_identical_input(self):
        experts = self.doc["expert_outputs"]
        dispatch = self.doc["dispatch_combine_from_native_input"]
        self.assertGreater(experts["count"], 0)
        self.assertGreaterEqual(experts["min_cosine"], 0.99)
        self.assertGreaterEqual(dispatch["min_cosine"], 0.99)
        # The full-run combine includes upstream bf16 drift; it is recorded
        # separately and must not be quoted as native-input parity.
        self.assertGreaterEqual(self.doc["combine"]["min_cosine"], 0.75)

    def test_evidence_names_a_real_artifact_and_trace(self):
        self.assertGreater(self.doc["tokens"], 0)
        self.assertGreater(self.doc["layers"], 0)
        self.assertGreater(self.doc["topk"], 0)
        self.assertTrue(self.doc["native"]["fields"].get("mode"))

    def test_cuda_moe_telemetry_counts_f32_router_gemv(self):
        """A total matmul count is not proof that the F32 router ran on CUDA.

        The dedicated counter increments only after a successful F32 GEMV
        through ``qwn_cuda_abi_f32_gemv``; the Granite artifact has no
        non-router F32 projection, so the two counters must agree.  The
        evidence is a real gateway telemetry snapshot with zero fallbacks.
        """
        if not CUDA_ROUTER_EVIDENCE.is_file():
            raise unittest.SkipTest(f"missing {CUDA_ROUTER_EVIDENCE}")
        row = json.loads(CUDA_ROUTER_EVIDENCE.read_text(encoding="utf-8"))
        self.assertEqual(row["backend_actual"], "cuda")
        self.assertGreater(row["gpu_matmul_count"], 0)
        self.assertGreater(row["cuda_f32_gemv_count"], 0)
        self.assertGreater(row["cuda_f32_router_gemv_count"], 0)
        self.assertEqual(row["cuda_f32_gemv_count"], row["cuda_f32_router_gemv_count"])
        self.assertEqual(row["cpu_fallback_count"], 0)
        self.assertEqual(row["unsupported_projection_count"], 0)
        self.assertEqual(row["cuda_kernel_type"], "q8-0-34-warp-f32")


if __name__ == "__main__":
    unittest.main()
