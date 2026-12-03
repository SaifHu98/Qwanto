"""Fixture-level conformance for dense architecture paths.

These fixtures are deliberately tiny and random.  They prove tensor mapping,
shape handling and top-1 logits against an independent HF run; they do not
claim production model quality or complete greedy identity.  The artifacts and
evidence are local-only because model files are never committed.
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

from tools.qwn_runtime_catalog import VERIFIED_COMPONENT, by_key  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class DenseConformanceFixtureTests(unittest.TestCase):
    FIXTURES = (
        ("dense_mistral_layout", 4),
        ("mqa", 2),
    )

    def test_fixture_top1_and_documented_greedy_boundary(self):
        for key, min_greedy in self.FIXTURES:
            entry = by_key(key)
            self.assertEqual(entry.status, VERIFIED_COMPONENT, key)
            self.assertEqual(len(entry.checkpoints), 1, key)
            checkpoint = entry.checkpoints[0]
            artifact = ROOT / checkpoint.artifact
            metrics_path = ROOT / checkpoint.metrics
            reference_path = ROOT / checkpoint.reference
            if not (artifact.is_file() and metrics_path.is_file()
                    and reference_path.is_file()):
                self.skipTest(f"{key}: local fixture evidence not present")
            self.assertEqual(_sha256(artifact), checkpoint.artifact_sha256, key)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            summary = metrics["summary"]
            self.assertEqual(summary["cases"], 5, key)
            self.assertEqual(summary["top1_matches"], 5, key)
            self.assertEqual(summary["top5_all_matches"], 5, key)
            self.assertGreaterEqual(summary["min_cosine"], 0.9999, key)
            self.assertGreaterEqual(summary["greedy_exact_cases"], min_greedy,
                                    key)
            self.assertLess(summary["greedy_exact_cases"], 5, key)
            self.assertIn("tiny random", checkpoint.notes.lower(), key)


if __name__ == "__main__":
    unittest.main()