"""Regression tests for the garbled-generation root cause.

A conversion used to succeed while silently keeping llama.cpp tensor names, so a
container could load with attention tensors for only a few of its layers and no
post-attention norms, and the decoder then produced nonsense. These tests pin
the fail-closed behaviour and check the shipped 4B artifact against it.
"""

from pathlib import Path

import pytest

from tools.qwn_convert import map_gguf_tensor_name, validate_tensor_set

MODEL_4B = Path(__file__).resolve().parents[2] / "experiments" / "results" / "4B_none.qwn"


def _complete_names(layers: int) -> list[str]:
    names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        names += [prefix + "input_layernorm.weight",
                  prefix + "post_attention_layernorm.weight",
                  prefix + "self_attn.q_proj.weight",
                  prefix + "self_attn.k_proj.weight",
                  prefix + "self_attn.v_proj.weight",
                  prefix + "self_attn.o_proj.weight",
                  prefix + "mlp.gate_proj.weight",
                  prefix + "mlp.up_proj.weight",
                  prefix + "mlp.down_proj.weight"]
    return names


def test_validator_accepts_complete_model():
    assert validate_tensor_set(_complete_names(4), 4) is True


def test_validator_accepts_hybrid_gdn_blocks():
    names = ["model.embed_tokens.weight", "model.norm.weight"]
    for layer in range(2):
        prefix = f"model.layers.{layer}."
        names += [prefix + "input_layernorm.weight",
                  prefix + "post_attention_layernorm.weight",
                  prefix + "self_attn.gdn_qkv.weight",
                  prefix + "self_attn.gdn_out.weight"]
    assert validate_tensor_set(names, 2) is True


def test_validator_rejects_missing_post_attention_norm():
    names = [n for n in _complete_names(3) if not n.endswith("post_attention_layernorm.weight")]
    with pytest.raises(ValueError) as excinfo:
        validate_tensor_set(names, 3)
    assert "lack norm tensors" in str(excinfo.value)
    assert "3/3" in str(excinfo.value)


def test_validator_rejects_layers_without_attention():
    names = [n for n in _complete_names(5) if ".layers.4.self_attn." not in n]
    with pytest.raises(ValueError) as excinfo:
        validate_tensor_set(names, 5)
    assert "neither attention" in str(excinfo.value)
    assert "1/5" in str(excinfo.value)


def test_validator_rejects_leaked_llama_names():
    names = _complete_names(1) + ["blk.0.ssm_a"]
    with pytest.raises(ValueError) as excinfo:
        validate_tensor_set(names, 1)
    assert "llama.cpp name" in str(excinfo.value)


def test_mapper_maps_hybrid_and_attention_tensors():
    assert map_gguf_tensor_name("blk.12.ssm_a") == "model.layers.12.self_attn.gdn_a"
    assert map_gguf_tensor_name("blk.7.ssm_out.weight") == "model.layers.7.self_attn.gdn_out.weight"
    assert map_gguf_tensor_name("blk.3.attn_q.weight") == "model.layers.3.self_attn.q_proj.weight"
    assert map_gguf_tensor_name("blk.3.ffn_norm.weight") == "model.layers.3.post_attention_layernorm.weight"
    assert map_gguf_tensor_name("token_embd.weight") == "model.embed_tokens.weight"


def test_mapper_refuses_unknown_block_tensor():
    with pytest.raises(ValueError) as excinfo:
        map_gguf_tensor_name("blk.5.mystery_tensor.weight")
    assert "unmapped GGUF tensor name" in str(excinfo.value)


def _container_names(path: Path) -> list[str]:
    import struct

    desc_fmt = "<64sIII4Q3QI"
    desc_size = struct.calcsize(desc_fmt)
    prefix_fmt = "<16sIIIIIIQ8Q"
    prefix_size = struct.calcsize(prefix_fmt)
    with path.open("rb") as handle:
        header = handle.read(4096)
        magic, _version, _flags, _arch, _total, inline, _res, _numel, *_dims = \
            struct.unpack_from(prefix_fmt, header, 0)
        assert magic.rstrip(b"\0") == b"QWANTO_NATIVE_V1"
        names = []
        for index in range(inline):
            row = struct.unpack_from(desc_fmt, header, prefix_size + index * desc_size)
            names.append(row[0].split(b"\0", 1)[0].decode())
        handle.seek(-8, 2)
        tail_offset = struct.unpack("<Q", handle.read(8))[0]
        handle.seek(tail_offset)
        overflow, reported_size, desc_offset, _index, _ = struct.unpack("<IIQQQ", handle.read(32))
        assert reported_size == desc_size
        for index in range(overflow):
            handle.seek(desc_offset + index * desc_size)
            row = struct.unpack(desc_fmt, handle.read(desc_size))
            names.append(row[0].split(b"\0", 1)[0].decode())
        return names


@pytest.mark.skipif(not MODEL_4B.is_file(), reason="4B_none.qwn artifact not present")
def test_shipped_4b_artifact_fails_validation():
    """The artifact that generated gibberish must be rejected by the new gate."""
    names = _container_names(MODEL_4B)
    with pytest.raises(ValueError) as excinfo:
        validate_tensor_set(names, 33)
    message = str(excinfo.value)
    assert "llama.cpp name" in message
    assert "lack norm tensors" in message
