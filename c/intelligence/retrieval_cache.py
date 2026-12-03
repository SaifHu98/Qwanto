"""
c/intelligence/retrieval_cache.py — LRU Retrieval Cache & Latency Profiling
=============================================================================

Provides microsecond-level caching for hybrid memory queries and query embeddings,
along with structured latency metrics across the inference pipeline:
- t_retrieval: Vector + BM25 + RRF lookup latency
- t_prompt: Context selection and prompt assembly
- t_prefill: Prompt token processing
- t_decode: Autoregressive token generation
"""

from __future__ import annotations

import collections
import hashlib
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class CacheEntry:
    key: str
    value: Any
    created_at: float
    hits: int = 0


@dataclass
class LatencyProfile:
    query: str
    mode: str  # 'baseline', 'bm25', 'dense', 'hybrid'
    retrieval_ms: float = 0.0
    prompt_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    tokens_generated: int = 0
    cache_hit: bool = False

    @property
    def total_latency_ms(self) -> float:
        return self.retrieval_ms + self.prompt_ms + self.prefill_ms + self.decode_ms

    @property
    def decode_tok_per_sec(self) -> float:
        if self.decode_ms <= 0:
            return 0.0
        return (self.tokens_generated / self.decode_ms) * 1000.0


class RetrievalCache:
    """Thread-safe bounded LRU cache for query embeddings and retrieved items."""

    def __init__(self, maxsize: int = 256, ttl_seconds: float = 300.0):
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._cache: collections.OrderedDict[str, CacheEntry] = collections.OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _hash_key(self, query: str, tier: Optional[str] = None, limit: int = 5) -> str:
        raw = f"{query.strip().lower()}|{tier or '*'}|{limit}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, query: str, tier: Optional[str] = None, limit: int = 5) -> Optional[Any]:
        key = self._hash_key(query, tier, limit)
        with self._lock:
            if key not in self._cache:
                self.misses += 1
                return None

            entry = self._cache[key]
            if time.time() - entry.created_at > self.ttl_seconds:
                del self._cache[key]
                self.misses += 1
                return None

            # Move to end (most recently used)
            self._cache.move_to_end(key)
            entry.hits += 1
            self.hits += 1
            return entry.value

    def put(self, query: str, value: Any, tier: Optional[str] = None, limit: int = 5) -> None:
        key = self._hash_key(query, tier, limit)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key].value = value
                self._cache[key].created_at = time.time()
                return

            if len(self._cache) >= self.maxsize:
                # Evict oldest
                self._cache.popitem(last=False)

            self._cache[key] = CacheEntry(key=key, value=value, created_at=time.time())

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            hit_ratio = (self.hits / total) if total > 0 else 0.0
            return {
                "size": len(self._cache),
                "maxsize": self.maxsize,
                "hits": self.hits,
                "misses": self.misses,
                "hit_ratio": round(hit_ratio, 4),
            }


class LatencyTracker:
    """Collects and aggregates latency profiles across benchmark runs."""

    def __init__(self):
        self.profiles: List[LatencyProfile] = []
        self._lock = threading.Lock()

    def record(self, profile: LatencyProfile) -> None:
        with self._lock:
            self.profiles.append(profile)

    def summary_by_mode(self) -> Dict[str, Dict[str, float]]:
        with self._lock:
            by_mode: Dict[str, List[LatencyProfile]] = {}
            for p in self.profiles:
                by_mode.setdefault(p.mode, []).append(p)

            res = {}
            for mode, items in by_mode.items():
                n = len(items)
                if n == 0:
                    continue
                res[mode] = {
                    "count": float(n),
                    "avg_retrieval_ms": round(sum(p.retrieval_ms for p in items) / n, 2),
                    "avg_prompt_ms": round(sum(p.prompt_ms for p in items) / n, 2),
                    "avg_prefill_ms": round(sum(p.prefill_ms for p in items) / n, 2),
                    "avg_decode_ms": round(sum(p.decode_ms for p in items) / n, 2),
                    "avg_total_ms": round(sum(p.total_latency_ms for p in items) / n, 2),
                    "avg_tok_per_sec": round(sum(p.decode_tok_per_sec for p in items) / n, 2),
                    "cache_hit_rate": round(sum(1.0 for p in items if p.cache_hit) / n, 4),
                }
            return res

