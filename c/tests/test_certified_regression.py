"""Permanent certification regression guard.

``experiments/certification/certified_models.json`` pins, per certified
container:

* the artifact SHA-256,
* the tokenizer EOS and selected topology fields,
* the independent HF reference (including one token-id probe),
* the logits metrics thresholds.

If a tokenizer or EOS change, a tensor-topology change, or a logits regression
lands, this test fails.  Model artifacts are large and not committed, so the
test skips the on-disk checks when a container is absent (CI), while still
validating the manifest schema and thresholds.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

from qwn_loader import QwnModel  # noqa: E402

MANIFEST = ROOT / "experiments/certification/certified_models.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class CertificationManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.models = cls.document["models"]

    def test_manifest_has_all_certified_models(self):
        keys = {model["key"] for model in self.models}
        self.assertEqual(keys, {
            "qwen35_4b_hybrid_q8",
            "qwen25_0_5b_dense_q8",
            "smollm2_135m_dense_q8",
            "granite_1b_a400m_moe_q8",
        })
        for model in self.models:
            self.assertEqual(len(model["sha256"]), 64, model["key"])
            self.assertTrue(model["tokenizer_probes"], model["key"])

    def test_containers_eos_topology_and_tensor_contract(self):
        for model in self.models:
            artifact = ROOT / model["artifact"]
            if not artifact.is_file():
                continue
            self.assertEqual(_sha256(artifact), model["sha256"], model["key"])
            container = QwnModel.open(artifact)
            try:
                self.assertEqual(container.config.get("eos_token_id"),
                                 model["eos_token_id"], model["key"])
                self.assertIn("__qwn.tokenizer", container, model["key"])
                self.assertIn("__qwn.config", container, model["key"])
                for key, expected in model.get("config", {}).items():
                    self.assertEqual(container.config.get(key), expected,
                                     f"{model['key']}:{key}")
            finally:
                container.close()

    def test_reference_token_probes_still_match(self):
        for model in self.models:
            reference_path = ROOT / model["reference"]
            if not reference_path.is_file():
                continue
            self.assertEqual(_sha256(reference_path),
                             model["reference_sha256"], model["key"])
            reference = json.loads(reference_path.read_text(encoding="utf-8"))
            cases = reference if isinstance(reference, list) else reference["cases"]
            for probe in model["tokenizer_probes"]:
                matching = [case for case in cases
                            if case.get("prompt") == probe["text"]]
                self.assertTrue(matching,
                                f"{model['key']}: probe text missing from reference")
                self.assertEqual(matching[0]["tokens"], probe["ids"],
                                 model["key"])

    def test_logits_thresholds_hold(self):
        for model in self.models:
            metrics_path = ROOT / model["metrics"]
            if not metrics_path.is_file():
                continue
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            threshold = model["thresholds"]
            if isinstance(metrics, list):
                self.assertTrue(metrics)
                self.assertTrue(all(row["top1_match"] for row in metrics),
                                model["key"])
                minimum = min(row["cosine"] for row in metrics)
            else:
                summary = metrics["summary"]
                self.assertEqual(summary["top1_matches"], summary["cases"],
                                 model["key"])
                minimum = summary["min_cosine"]
            self.assertGreaterEqual(minimum, threshold["min_cosine"],
                                    model["key"])

    def test_tokenizer_parity_evidence(self):
        """Pin exact-encode coverage; the former NFC gap is closed."""
        parity_path = ROOT / "experiments/results/tokenizer_parity.json"
        if not parity_path.is_file():
            self.skipTest("tokenizer parity evidence not present")
        parity = {row["key"]: row for row in
                  json.loads(parity_path.read_text(encoding="utf-8"))}
        for model in self.models:
            expected = model.get("tokenizer_parity")
            row = parity.get(model["key"])
            if not expected or not row:
                continue
            self.assertGreaterEqual(row["summary"]["exact"],
                                    expected["exact"], model["key"])
            mismatches = {case["case"] for case in row["cases"]
                          if not case["match"]}
            self.assertEqual(row["summary"]["exact"], row["summary"]["cases"],
                             model["key"])
            self.assertEqual(mismatches, set(), model["key"])


if __name__ == "__main__":
    unittest.main()
