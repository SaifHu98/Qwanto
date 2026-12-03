"""Real multi-slot isolation tests using the native runtime.

The matrix harness only checked that a slot's unique marker did not appear in
another slot's text.  A model may simply never emit that marker, so that check
alone cannot prove state isolation.  These tests instead:

* run two real ``qwnrun`` workers through ``EnginePool`` with different
  prompts, assert that the outputs differ, then reuse each slot in alternating
  order and require byte-identical deterministic output and stable PIDs;
* run two real Qwen3.5 workers, prefill different token sequences, and read the
  native ``STATE kv=... gdn=...`` hashes.  The KV and GDN hashes must differ
  between workers, must be non-empty, and must be reproduced after each worker
  has been reused.  An intermediate third sequence proves the state is reset,
  not accumulated.

The Qwen2.5 artifact is dense, so its GDN hash is the empty FNV basis.  The
GDN isolation assertion therefore uses the real Qwen3.5 GDN artifact; no fake
state or mocked hash is accepted.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

import openai_server

ROOT = Path(__file__).resolve().parents[2]
QWEN25_MODEL = ROOT / "experiments" / "results" / "qwen25_0_5b_q8_0.qwn"
QWEN35_MODEL = ROOT / "experiments" / "results" / "q35_4b_hf_q8_0.qwn"
EMPTY_FNV1A = 1469598103934665603


def _engine_path() -> Path:
    override = os.environ.get("QWANTO_QWNRUN")
    candidates = [Path(override)] if override else []
    candidates += [ROOT / "c" / "qwnrun.exe", ROOT / "c" / "qwnrun"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    pytest.skip("real qwnrun binary is not built")


def _model_path(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"real .qwn model not found: {path}")
    return path


def _worker_env(model: Path, ctx: int, max_tokens: int) -> dict[str, str]:
    return dict(
        os.environ,
        SNAP=str(model),
        SERVE="1",
        SERVE_BATCH="1",
        CTX=str(ctx),
        NGEN=str(max_tokens),
        KV_SLOTS="1",
        QWANTO_DISABLE_SETTINGS="1",
    )


@dataclass(frozen=True)
class SlotState:
    kv: int
    gdn: int
    pos: int


class QwnSlot:
    """A real qwnrun process driven through its line protocol.

    This is deliberately test-only: it gives the test access to the native
    ``PREFILL_IDS``/``STATE`` probes without changing the production ABI.
    """

    def __init__(self, executable: Path, model: Path, *, ctx: int = 128,
                 max_tokens: int = 8, threads: int = 4) -> None:
        self.process = subprocess.Popen(
            [
                str(executable), "8", "--backend", "cpu",
                "--ctx-size", str(ctx), "--max-tokens", str(max_tokens),
                "--threads", str(threads),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            env=_worker_env(model, ctx, max_tokens),
        )
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    @property
    def pid(self) -> int:
        return self.process.pid

    def _readline(self) -> bytes:
        line = self.process.stdout.readline()
        if not line:
            raise AssertionError(
                f"qwnrun {self.pid} exited unexpectedly (code={self.process.poll()})")
        return line

    def _wait_ready(self) -> None:
        while True:
            line = self._readline()
            if b"READY" in line:
                return
            if line.startswith(b"ERROR"):
                raise AssertionError(f"qwnrun {self.pid} failed to start: {line!r}")

    def prefill_state(self, base: int, count: int = 16) -> SlotState:
        """Prefill a deterministic native sequence and return its state hash."""
        self.process.stdin.write(f"PREFILL_IDS {count} {base}\n".encode())
        self.process.stdin.flush()
        while True:
            line = self._readline()
            if line.startswith(b"STATE "):
                fields = {}
                for item in line.decode("ascii").split()[1:]:
                    key, value = item.split("=", 1)
                    fields[key] = value
                return SlotState(
                    kv=int(fields["kv"], 16),
                    gdn=int(fields["gdn"], 16),
                    pos=int(fields["pos"]),
                )
            if line.startswith(b"ERROR"):
                raise AssertionError(f"qwnrun {self.pid} prefill failed: {line!r}")

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout):
            if stream is not None:
                stream.close()

    def __enter__(self) -> "QwnSlot":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def test_real_pool_slots_keep_distinct_outputs_and_recover_after_reuse():
    """Different prompts, distinct PIDs, then exact replay after cross-slot use."""
    executable = _engine_path()
    model = _model_path(QWEN25_MODEL)
    pool = openai_server.EnginePool(
        str(executable), str(model), cap=8, max_tokens=8,
        env=_worker_env(model, 256, 8), slots=2,
        runtime_config={"backend": "cpu", "threads": 4,
                        "context_size": 256, "max_tokens": 8},
        ctx_size=256,
    )

    def run(prompt: str, slot: int) -> tuple[str, int]:
        chunks: list[str] = []
        stats = pool.generate(prompt, 8, 0.0, 1.0, chunks.append, slot)
        return "".join(chunks), int(stats["pid"])

    try:
        # The prompts are intentionally different and the greedy outputs are
        # different token sequences, not absence-of-marker assertions.
        a1, pid_a1 = run("A A A A A A A A", 0)
        b1, pid_b1 = run("B B B B B B B B", 1)
        # Reuse slot 0 only after slot 1 has generated, and vice versa.
        a2, pid_a2 = run("A A A A A A A A", 0)
        b2, pid_b2 = run("B B B B B B B B", 1)
    finally:
        pool.close()

    assert a1.strip().startswith("A")
    assert b1.strip().startswith("B")
    assert a1 != b1
    assert a1 == a2, "slot 0 output changed after slot 1 ran"
    assert b1 == b2, "slot 1 output changed after slot 0 ran"
    assert pid_a1 != pid_b1, "two slots must be different native processes"
    assert pid_a1 == pid_a2, "slot 0 was replaced instead of reused"
    assert pid_b1 == pid_b2, "slot 1 was replaced instead of reused"


def test_real_qwen35_kv_and_gdn_state_is_process_local_after_reuse():
    """Native KV and GDN hashes differ by slot and survive reuse deterministically."""
    executable = _engine_path()
    model = _model_path(QWEN35_MODEL)
    with QwnSlot(executable, model) as slot0, QwnSlot(executable, model) as slot1:
        assert slot0.pid != slot1.pid
        a1 = slot0.prefill_state(137)
        b1 = slot1.prefill_state(9001)
        assert a1.pos == b1.pos == 16
        assert a1.kv != b1.kv
        assert a1.gdn != b1.gdn
        assert a1.gdn != EMPTY_FNV1A, "Qwen3.5 must expose real GDN state"
        assert b1.gdn != EMPTY_FNV1A, "Qwen3.5 must expose real GDN state"

        # Put a third sequence through slot 0.  If state were shared or
        # accumulated, replaying A could not reproduce the original hashes.
        a_other = slot0.prefill_state(4242)
        assert a_other.kv != a1.kv
        assert a_other.gdn != a1.gdn
        a2 = slot0.prefill_state(137)
        b2 = slot1.prefill_state(9001)
        assert a2 == a1, "slot 0 KV/GDN state was perturbed by reuse"
        assert b2 == b1, "slot 1 KV/GDN state was perturbed by reuse"
