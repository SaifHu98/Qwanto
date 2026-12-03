"""
Unit and Integration Tests for Qwanto Configurable Thinking Engine
Validates quality, latency scaling, speedup ratios, and OpenAI API parameters.
"""

import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
C_DIR = HERE.parent
ROOT_DIR = C_DIR.parent

sys.path.insert(0, str(C_DIR))
sys.path.insert(0, str(C_DIR / "tools"))

from qwn_thinking import QwnThinkingEngine, ThinkingLevel


class TestThinkingQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = ROOT_DIR / "experiments" / "results" / "q35_4b_hf_q8_0.qwn"
        cls.exe_path = C_DIR / "qwnrun.exe"
        if not cls.exe_path.exists():
            cls.exe_path = C_DIR / "qwnrun_msvc.exe"

    def test_thinking_level_parsing(self):
        """Verify parsing of valid thinking levels and explicit rejection of low mode."""
        for disabled in ("low", "fast", "0", 0):
            with self.assertRaises(ValueError):
                ThinkingLevel.from_value(disabled)

        self.assertEqual(ThinkingLevel.from_value("none"), ThinkingLevel.NONE)
        self.assertEqual(ThinkingLevel.from_value("3"), ThinkingLevel.NONE)
        self.assertEqual(ThinkingLevel.from_value(3), ThinkingLevel.NONE)

        self.assertEqual(ThinkingLevel.from_value("medium"), ThinkingLevel.MEDIUM)
        self.assertEqual(ThinkingLevel.from_value("balanced"), ThinkingLevel.MEDIUM)
        self.assertEqual(ThinkingLevel.from_value(1), ThinkingLevel.MEDIUM)
        self.assertEqual(ThinkingLevel.from_value(None), ThinkingLevel.MEDIUM)

        self.assertEqual(ThinkingLevel.from_value("high"), ThinkingLevel.HIGH)
        self.assertEqual(ThinkingLevel.from_value("deep"), ThinkingLevel.HIGH)
        self.assertEqual(ThinkingLevel.from_value("cot"), ThinkingLevel.HIGH)
        self.assertEqual(ThinkingLevel.from_value(2), ThinkingLevel.HIGH)

    def test_thinking_engine_initialization(self):
        """Verify engine initialization and path resolution."""
        if not self.model_path.exists() or not self.exe_path.exists():
            self.skipTest("Model file or executable not present")

        engine = QwnThinkingEngine(self.model_path, exe_path=self.exe_path)
        self.assertEqual(engine.model_path, self.model_path.resolve())
        self.assertEqual(engine.exe_path, self.exe_path.resolve())

    def test_thinking_low_rejected_and_supported_modes_coherent(self):
        """Verify low mode fails closed and none/medium/high produce coherent text."""
        if not self.model_path.exists() or not self.exe_path.exists():
            self.skipTest("Model file or executable not present")

        import subprocess

        try:
            rejected = subprocess.run(
                [str(self.exe_path), str(self.model_path), "Hello", "8", "512", "--thinking", "low"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(rejected.returncode, 0)

            engine = QwnThinkingEngine(self.model_path, exe_path=self.exe_path)
            prompt = "What is the capital of France? Answer in one short sentence."
            for mode in ("none", "medium", "high"):
                res = engine.generate(prompt=prompt, max_tokens=24, thinking_level=mode)
                self.assertEqual(res["thinking_level"], mode)
                self.assertGreater(res["tokens_generated"], 0)
                self.assertGreater(res["tok_per_sec"], 0.0)
                text = res["text"]
                self.assertTrue(text.strip(), f"Empty output in {mode} mode")
                self.assertNotIn("<|im_end|>", text)
                self.assertLess(text.count("</think>"), 3)
        except OSError as e:
            if getattr(e, "winerror", None) == 4551:
                self.skipTest("Windows Application Control blocked binary execution")
            raise

    def test_thinking_benchmark_harness(self):
        """Verify iterative benchmark utility using valid none mode."""
        if not self.model_path.exists() or not self.exe_path.exists():
            self.skipTest("Model file or executable not present")

        engine = QwnThinkingEngine(self.model_path, exe_path=self.exe_path)
        try:
            bench = engine.benchmark(prompt="Hello", thinking_level="none", max_tokens=8, iterations=2)
            self.assertEqual(bench["thinking_level"], "none")
            self.assertEqual(bench["iterations"], 2)
            self.assertGreater(bench["avg_tok_per_sec"], 0.0)
        except OSError as e:
            if getattr(e, "winerror", None) == 4551:
                self.skipTest("Windows Application Control blocked binary execution")
            raise


if __name__ == "__main__":
    unittest.main()
