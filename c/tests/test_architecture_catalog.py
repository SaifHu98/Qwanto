"""Capability catalog invariants.

These tests enforce the mission rule: registration/classification is not
support.  A CERTIFIED row must carry a checkpoint, an independent reference
and a metrics artifact, and its stored metrics must still meet the declared
thresholds when the artifacts are present on the host.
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

from tools.qwn_runtime_catalog import (  # noqa: E402
    CERTIFIED, NOT_CERTIFIED, VERIFIED_COMPONENT, by_key, catalog, render_table,
)


class CatalogTests(unittest.TestCase):
    def test_keys_are_unique(self):
        keys = [entry.key for entry in catalog()]
        self.assertEqual(len(keys), len(set(keys)))

    def test_certified_rows_have_evidence(self):
        for entry in catalog():
            if entry.status != CERTIFIED:
                continue
            self.assertTrue(entry.checkpoints, entry.key)
            self.assertNotEqual(entry.execution_path, "none", entry.key)
            for checkpoint in entry.checkpoints:
                self.assertTrue(checkpoint.reference, checkpoint.name)
                self.assertTrue(checkpoint.metrics, checkpoint.name)
                self.assertEqual(len(checkpoint.artifact_sha256), 64)

    def test_unsupported_families_are_not_certified(self):
        for key in ("mamba_ssm", "rwkv", "multimodal_vlm",
                    "embedding_rerank", "mqa", "dense_mistral_layout"):
            entry = by_key(key)
            if key in ("mqa", "dense_mistral_layout"):
                # Fixture-level top-1 conformance only; never CERTIFIED.
                self.assertIn(entry.status, (NOT_CERTIFIED, VERIFIED_COMPONENT), key)
            else:
                self.assertEqual(entry.status, NOT_CERTIFIED, key)
            if key in ("mamba_ssm", "rwkv", "embedding_rerank"):
                self.assertEqual(entry.execution_path, "none", key)
            if key == "multimodal_vlm":
                self.assertTrue(entry.execution_path.startswith("none"), key)

    def test_certified_artifacts_and_metrics(self):
        for entry in catalog():
            if entry.status != CERTIFIED:
                continue
            for checkpoint in entry.checkpoints:
                artifact = ROOT / checkpoint.artifact
                if not artifact.is_file():
                    continue  # model artifacts are not committed
                digest = hashlib.sha256()
                with artifact.open("rb") as stream:
                    for block in iter(lambda: stream.read(16 << 20), b""):
                        digest.update(block)
                self.assertEqual(digest.hexdigest(), checkpoint.artifact_sha256,
                                 checkpoint.artifact)
                metrics_path = ROOT / checkpoint.metrics
                if not metrics_path.is_file():
                    continue
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                if isinstance(metrics, list):
                    # Qwen3.5 stores one object per case, not a summary.
                    if metrics and "top1_match" in metrics[0]:
                        self.assertTrue(all(row["top1_match"] for row in metrics),
                                        checkpoint.metrics)
                    continue
                summary = metrics.get("summary")
                if not summary:
                    continue
                self.assertEqual(summary["top1_matches"], summary["cases"],
                                 checkpoint.metrics)
                self.assertGreaterEqual(summary["min_cosine"], 0.99,
                                        checkpoint.metrics)

    def test_render_table_mentions_every_entry(self):
        table = render_table()
        for entry in catalog():
            self.assertIn(entry.key, table)


if __name__ == "__main__":
    unittest.main()
