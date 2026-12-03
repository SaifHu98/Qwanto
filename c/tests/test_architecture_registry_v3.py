"""Registry coverage for families added by the universal-runtime mission.

Registration is classification only.  These tests assert that a family is
identified with real metadata evidence and that every non-executable family
carries an explicit constraint saying so.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

from tools.qwn_arch_registry import ArchRegistry  # noqa: E402
from tools.qwn_model_ir import ModelDims, TensorNode  # noqa: E402


def _node(name: str, shape=None) -> TensorNode:
    return TensorNode(name=name, shape=list(shape or []))


class ExtendedRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = ArchRegistry()

    def test_granite_moe_selects_moe(self):
        meta = {
            "architectures": ["GraniteMoeForCausalLM"],
            "model_type": "granitemoe",
            "hidden_size": 1024, "intermediate_size": 512,
            "num_hidden_layers": 24, "num_attention_heads": 16,
            "num_key_value_heads": 8, "vocab_size": 49155,
            "num_local_experts": 32, "num_experts_per_tok": 8,
        }
        adapter, conf = self.registry.select(meta, [])
        self.assertEqual(adapter.name, "moe")
        self.assertGreaterEqual(conf.score, 0.90)

    def test_rwkv_detected_and_marked_unexecutable(self):
        adapter, conf = self.registry.select(
            {"architectures": ["Rwkv7ForCausalLM"], "model_type": "rwkv"}, [])
        self.assertEqual(adapter.name, "rwkv")
        self.assertGreaterEqual(conf.score, 0.90)
        self.assertTrue(any("not implemented" in c for c in conf.hard_constraints))

    def test_embedding_detected_and_marked_unexecutable(self):
        meta = {"architectures": ["BertModel"], "model_type": "bert",
                "hidden_size": 384, "num_attention_heads": 12,
                "num_hidden_layers": 6, "vocab_size": 30522}
        adapter, conf = self.registry.select(meta, [])
        self.assertEqual(adapter.name, "embedding_rerank")
        self.assertGreaterEqual(conf.score, 0.90)
        self.assertTrue(any("pooling" in c for c in conf.hard_constraints))

    def test_multimodal_detected_by_vision_tower(self):
        meta = {"architectures": ["LlavaForConditionalGeneration"],
                "vision_config": {"hidden_size": 1024}}
        tensors = [_node("model.vision_tower.encoder.weight", [1024, 1024])]
        adapter, conf = self.registry.select(meta, tensors)
        self.assertEqual(adapter.name, "multimodal")
        self.assertTrue(any("vision tower" in c for c in conf.hard_constraints))

    def test_qwen35_stays_hybrid_despite_optional_vision_config(self):
        meta = {"architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5", "vision_config": {},
                "hidden_size": 2560, "num_hidden_layers": 32,
                "num_attention_heads": 16, "num_key_value_heads": 4,
                "head_dim": 256, "vocab_size": 248320}
        tensors = [
            _node("model.layers.0.linear_attn.in_proj_qkv.weight", [2560, 8192]),
            _node("model.layers.0.linear_attn.out_proj.weight", [4096, 2560]),
            _node("model.layers.3.self_attn.q_proj.weight", [2560, 8192]),
        ]
        adapter, conf = self.registry.select(meta, tensors)
        self.assertEqual(adapter.name, "hybrid_ssm")
        self.assertGreaterEqual(conf.score, 0.90)

    def test_unknown_still_refuses_aggressive_quantization(self):
        adapter, conf = self.registry.select({"architectures": ["Imaginary"]}, [])
        self.assertLess(conf.score, 0.90)
        self.assertTrue(any("Q2" in c for c in conf.hard_constraints))

    def test_registration_does_not_imply_execution(self):
        """A classifier builds an IR; it must not claim a cache/backend run."""
        for meta in ({"architectures": ["Rwkv7ForCausalLM"]},
                     {"architectures": ["BertModel"], "model_type": "bert"}):
            adapter, _ = self.registry.select(meta, [])
            graph = adapter.build_graph(meta, [])
            # ``qwn_arch_registry`` imports qwn_model_ir as a top-level
            # module while the test imports it as ``tools.qwn_model_ir``;
            # compare structurally rather than by class identity.
            self.assertTrue(hasattr(graph.dims, "hidden_size"))
            self.assertEqual(type(graph.dims).__name__, ModelDims.__name__)
            # No execution evidence is attached by registration.
            self.assertEqual(graph.nodes, [])
            self.assertFalse(graph.mtp_plan.enabled)


if __name__ == "__main__":
    unittest.main()
