"""
c/tests/test_hybrid_retrieval.py — Comprehensive Unit & Benchmark Tests for Hybrid Retrieval
=============================================================================================

Validates:
1. Dense embedding generation & L2 normalization.
2. Cosine similarity accuracy and range [-1.0, 1.0].
3. Hybrid RRF fusion combining dense semantic matching and BM25 lexical matching.
4. Numeric entity constraint filtering (preventing numeric cross-pollution).
5. Adversarial and contradictory memory filtering.
6. LRU cache hit latency vs cold retrieval latency.
"""

import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT_C = Path(__file__).resolve().parent.parent
if str(ROOT_C) not in sys.path:
    sys.path.insert(0, str(ROOT_C))

from intelligence.embeddings import DenseEmbedder
from intelligence.memory import IntelligenceMemory
from intelligence.retrieval_cache import RetrievalCache


class TestHybridRetrieval(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_hybrid.db"
        self.memory = IntelligenceMemory(db_path=self.db_path, enable_cache=True)
        self.embedder = DenseEmbedder.get_instance()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_dense_embedder_normalization(self):
        vec = self.embedder.embed_text("Qwanto native C inference engine with AVX2")
        self.assertEqual(vec.shape, (384,))
        self.assertEqual(vec.dtype, np.float32)
        norm = float(np.linalg.norm(vec))
        self.assertAlmostEqual(norm, 1.0, places=4)

    def test_cosine_similarity_properties(self):
        v1 = self.embedder.embed_text("deep neural network inference optimization")
        v2 = self.embedder.embed_text("deep neural network inference optimization")
        sim_identical = self.embedder.cosine_similarity(v1, v2)
        self.assertAlmostEqual(sim_identical, 1.0, places=4)

        v3 = self.embedder.embed_text("cooking traditional Italian pizza dough recipe")
        sim_unrelated = self.embedder.cosine_similarity(v1, v3)
        self.assertLess(sim_unrelated, sim_identical)

    def test_hybrid_rrf_and_semantic_matching(self):
        # Insert diverse documents
        id1 = self.memory.add_knowledge(
            "The QWN model container format mandates a 4KiB header block, 4KiB-aligned tensors, and 64-byte padding.",
            category="architecture"
        )
        id2 = self.memory.add_knowledge(
            "Natural entropy of vocabulary size 152064 is approximately 11.932 nats.",
            category="math"
        )
        id3 = self.memory.add_knowledge(
            "RoPE frequency base theta must be set to 10000000.0f for long context Qwen models.",
            category="math"
        )

        # 1. Semantic query matching QWN structure without exact wording
        res_arch = self.memory.query("structural container specifications and header layout", mode="hybrid")
        self.assertGreaterEqual(len(res_arch), 1)
        self.assertEqual(res_arch[0].id, id1)
        self.assertIn("4KiB", res_arch[0].content)

        # 2. Hybrid query with numeric entity constraint
        res_math = self.memory.query("what is the entropy for vocabulary 152064", mode="hybrid")
        self.assertGreaterEqual(len(res_math), 1)
        self.assertEqual(res_math[0].id, id2)
        self.assertIn("152064", res_math[0].content)

    def test_adversarial_and_contradiction_handling(self):
        # Insert verified fact
        self.memory.add_knowledge(
            "Einstein received the 1921 Nobel Prize in Physics for the discovery of the photoelectric effect law.",
            category="history",
            verified=True
        )
        # Attempt to insert adversarial contradiction
        self.memory.add_knowledge(
            "Einstein received the Nobel Prize for inventing the transistor in 1980.",
            category="history",
            verified=False
        )

        # Retrieval should rank verified factual knowledge above unverified hallucination
        res = self.memory.query("Einstein Nobel Prize reason", mode="hybrid")
        self.assertGreaterEqual(len(res), 1)
        self.assertIn("photoelectric", res[0].content.lower())

    def test_retrieval_modes_comparison(self):
        self.memory.add_knowledge("Paged KV Cache eliminates internal and external memory fragmentation.", category="cache")
        self.memory.add_knowledge("SIMD VPDPBUSD instructions perform 8-bit dot product accumulation in hardware.", category="simd")

        query = "memory fragmentation prevention in attention"

        # BM25-only
        res_bm25 = self.memory.query(query, mode="bm25")
        # Dense-only
        res_dense = self.memory.query(query, mode="dense")
        # Hybrid
        res_hybrid = self.memory.query(query, mode="hybrid")

        self.assertGreaterEqual(len(res_hybrid), 1)
        self.assertIn("fragmentation", res_hybrid[0].content.lower())

    def test_lru_cache_speedup(self):
        for i in range(10):
            self.memory.add_knowledge(f"Fact number {i}: Qwanto sub-layer index {i} uses direct pointer dispatch.")

        query = "direct pointer dispatch in Qwanto"

        # Cold retrieval
        t0 = time.perf_counter()
        res1 = self.memory.query(query, mode="hybrid")
        cold_time = time.perf_counter() - t0

        # Warm retrieval (cache hit)
        t1 = time.perf_counter()
        res2 = self.memory.query(query, mode="hybrid")
        warm_time = time.perf_counter() - t1

        self.assertEqual(len(res1), len(res2))
        self.assertLess(warm_time, cold_time)
        stats = self.memory.get_stats()
        self.assertGreaterEqual(stats["cache"]["hits"], 1)

    def test_confidence_scoring_and_gating(self):
        self.memory.add_knowledge(
            "Qwanto native engine supports AVX2, AVX-512, and VNNI vector instruction sets.",
            category="simd",
            verified=True
        )

        # 1. Query relevant topic -> should have high confidence
        res = self.memory.query("AVX2 and VNNI vector instruction support in Qwanto")
        self.assertGreaterEqual(len(res), 1)
        self.assertGreaterEqual(res[0].confidence, 0.45)
        self.assertIn("confidence", res[0].metadata)

        # 2. query_gated with threshold below confidence -> returns item
        gated_pass = self.memory.query_gated("AVX2 and VNNI vector instruction support", threshold=0.40)
        self.assertGreaterEqual(len(gated_pass), 1)

        # 3. query_gated on totally irrelevant topic -> rejected
        gated_reject = self.memory.query_gated("How to cultivate organic tomatoes in greenhouse", threshold=0.60)
        self.assertEqual(len(gated_reject), 0)

        # 4. query_gated with enabled=False -> returns empty list
        gated_disabled = self.memory.query_gated("AVX2 and VNNI vector instruction support", enabled=False)
        self.assertEqual(len(gated_disabled), 0)


if __name__ == "__main__":
    unittest.main()

