"""Isolation and lifecycle tests for the gateway's process-per-slot pool.

These use a fake Engine so they exercise pool state transitions without
launching qwnrun.  The real multi-slot measurements are in
``experiments/results/multislot_matrix.json``.
"""

from __future__ import annotations

import threading

import pytest

import openai_server


class FakeEngine:
    instances: list["FakeEngine"] = []
    barrier: threading.Barrier | None = None

    def __init__(self, *args, **kwargs):
        self.index = len(FakeEngine.instances)
        FakeEngine.instances.append(self)
        self.closed = False
        self.dispatcher_error = None
        self.aborted = False
        self.behavior = "normal"
        self.process = self
        self.thinking_levels = []

    def poll(self):
        return 0 if self.closed else None

    def abort(self):
        self.aborted = True
        self.closed = True

    def close(self):
        self.closed = True

    def stderr_tail(self, limit=1500):
        return ""

    def generate(self, prompt, max_tokens, temperature, top_p, on_text,
                 cache_slot=0, cancelled=None, on_cancel=None, thinking_level=None):
        self.thinking_levels.append(thinking_level)
        if cancelled and cancelled():
            if on_cancel:
                on_cancel()
            raise openai_server.ClientCancelled("client disconnected")
        if self.behavior == "cancel":
            if on_cancel:
                on_cancel()
            raise openai_server.ClientCancelled("client disconnected")
        if self.behavior == "barrier":
            assert FakeEngine.barrier is not None
            FakeEngine.barrier.wait(timeout=2)
        on_text(f"worker-{self.index}")
        return {"prompt_tokens": 1, "completion_tokens": 1,
                "length_limited": False}


@pytest.fixture(autouse=True)
def reset_fake_engines(monkeypatch):
    FakeEngine.instances = []
    FakeEngine.barrier = None
    monkeypatch.setattr(openai_server, "Engine", FakeEngine)
    yield


def make_pool(slots=2, backend="cpu"):
    return openai_server.EnginePool(
        "exe", "model", slots=slots, runtime_config={"backend": backend})


def test_pool_starts_one_isolated_worker_per_slot():
    pool = make_pool(4)
    assert len({id(worker) for worker in pool.workers}) == 4
    assert [worker.index for worker in pool.workers] == [0, 1, 2, 3]
    pool.close()


def test_two_requests_run_in_parallel_on_distinct_workers():
    pool = make_pool(2)
    FakeEngine.barrier = threading.Barrier(2)
    for worker in pool.workers:
        worker.behavior = "barrier"
    outputs = {}

    def run(name, slot):
        chunks = []
        pool.generate("q", 1, 0.0, 1.0, chunks.append, slot)
        outputs[name] = "".join(chunks)

    threads = [threading.Thread(target=run, args=("a", 0)),
               threading.Thread(target=run, args=("b", 1))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)
        assert not thread.is_alive()
    assert set(outputs.values()) == {"worker-0", "worker-1"}
    pool.close()


def test_cancellation_replaces_only_the_cancelled_worker_and_recovers():
    pool = make_pool(2)
    old = list(pool.workers)
    old[0].behavior = "cancel"
    with pytest.raises(openai_server.ClientCancelled):
        pool.generate("q", 1, 0.0, 1.0, lambda _: None, 0)
    assert old[0].aborted
    assert pool.workers[0] is not old[0]
    assert pool.workers[1] is old[1]
    assert len(FakeEngine.instances) == 3
    chunks = []
    pool.generate("recover", 1, 0.0, 1.0, chunks.append, 0)
    assert chunks == [f"worker-{pool.workers[0].index}"]
    assert all(pool._idle)
    pool.close()


def test_cuda_multi_slot_is_refused_before_starting_workers():
    with pytest.raises(RuntimeError, match="requires --backend cpu"):
        make_pool(2, backend="cuda")
    assert FakeEngine.instances == []


def test_pool_forwards_thinking_level_per_request():
    pool = make_pool(2)
    chunks = []
    pool.generate("q1", 1, 0.0, 1.0, chunks.append, 0, thinking_level="high")
    pool.generate("q2", 1, 0.0, 1.0, chunks.append, 1, thinking_level="none")
    pool.generate("q3", 1, 0.0, 1.0, chunks.append, 0)
    assert pool.workers[0].thinking_levels == ["high", None]
    assert pool.workers[1].thinking_levels == ["none"]
    pool.close()
