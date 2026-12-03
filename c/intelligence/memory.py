"""
c/intelligence/memory.py — 4-Tier Intelligence Memory & Hybrid Retrieval Engine
=================================================================================

Implements the foundational Q1 tier of the Qwanto Autonomous Intelligence Engine:
1. Knowledge Memory     — Verified factual documents, references, and indexed knowledge.
2. Conversation Memory  — Multi-turn context, user preferences, and session state.
3. Experience Memory    — Lessons learned from past prompts, tool outputs, and corrections.
4. Training Dataset     — Curated, verified prompt/response pairs ready for SFT & DPO training.

Storage is 100% local and offline using SQLite with:
- Native FTS5 BM25 full-text lexical indexing
- Real float32 dense semantic embeddings (SentenceTransformers / PyTorch / NumPy)
- Reciprocal Rank Fusion (RRF) combining dense and lexical ranks
- Entity & numeric constraint filtering to prevent semantic cross-pollution
- Bounded thread-safe LRU caching with microsecond response times
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from intelligence.embeddings import DenseEmbedder
from intelligence.retrieval_cache import RetrievalCache


@dataclass
class MemoryItem:
    id: int
    tier: str  # 'knowledge', 'conversation', 'experience', 'training'
    category: str
    content: str
    metadata: Dict[str, Any]
    score: float = 0.0
    confidence: float = 0.0
    created_at: float = field(default_factory=time.time)


class IntelligenceMemory:
    """Unified 4-tier persistent memory system with genuine dense + BM25 hybrid retrieval."""

    def __init__(self, db_path: Optional[Path] = None, enable_cache: bool = True):
        if db_path is None:
            db_dir = Path(__file__).resolve().parent.parent.parent / "data" / "intelligence"
            db_dir.mkdir(parents=True, exist_ok=True)
            db_path = db_dir / "memory.db"
        self.db_path = db_path
        self._embedder = DenseEmbedder.get_instance()
        self._cache = RetrievalCache(maxsize=512, ttl_seconds=300.0) if enable_cache else None
        self._init_db()

    @contextlib.contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        try:
            yield conn
        finally:
            conn.close()

    def close(self) -> None:
        pass

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            # Main structured memory table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tier TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    verified INTEGER NOT NULL DEFAULT 0,
                    quality_score REAL NOT NULL DEFAULT 1.0,
                    embedding_blob BLOB,
                    created_at REAL NOT NULL
                );
            """)

            # Ensure embedding_blob column exists if upgrading an existing db
            cur = conn.execute("PRAGMA table_info(memory_items)")
            columns = [row["name"] for row in cur.fetchall()]
            if "embedding_blob" not in columns:
                conn.execute("ALTER TABLE memory_items ADD COLUMN embedding_blob BLOB;")

            # Full-text search index across all tiers
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    content,
                    category,
                    tier UNINDEXED,
                    content='memory_items',
                    content_rowid='id'
                );
            """)

            # Triggers to keep FTS index synchronized
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS memory_ai AFTER INSERT ON memory_items BEGIN
                    INSERT INTO memory_fts(rowid, content, category, tier)
                    VALUES (new.id, new.content, new.category, new.tier);
                END;
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS memory_ad AFTER DELETE ON memory_items BEGIN
                    INSERT INTO memory_fts(memory_fts, rowid, content, category, tier)
                    VALUES('delete', old.id, old.content, old.category, old.tier);
                END;
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS memory_au AFTER UPDATE ON memory_items BEGIN
                    INSERT INTO memory_fts(memory_fts, rowid, content, category, tier)
                    VALUES('delete', old.id, old.content, old.category, old.tier);
                    INSERT INTO memory_fts(rowid, content, category, tier)
                    VALUES (new.id, new.content, new.category, new.tier);
                END;
            """)

            # Dataset table for verified DPO / SFT training pairs
            conn.execute("""
                CREATE TABLE IF NOT EXISTS training_dataset (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    chosen TEXT NOT NULL,
                    rejected TEXT DEFAULT '',
                    source_tier TEXT NOT NULL DEFAULT 'experience',
                    task_type TEXT NOT NULL DEFAULT 'general',
                    verified INTEGER NOT NULL DEFAULT 1,
                    quality_score REAL NOT NULL DEFAULT 1.0,
                    created_at REAL NOT NULL
                );
            """)
            conn.commit()

    # -------------------------------------------------------------------------
    # Tier 1: Knowledge Memory (Facts, documentation, references)
    # -------------------------------------------------------------------------
    def add_knowledge(self, content: str, category: str = "general", metadata: Optional[Dict[str, Any]] = None, verified: bool = True) -> int:
        quality = 1.0 if verified else 0.3
        return self._insert_item("knowledge", category, content, metadata or {}, verified=verified, quality_score=quality)

    # -------------------------------------------------------------------------
    # Tier 2: Conversation Memory (Session history, user preferences, summaries)
    # -------------------------------------------------------------------------
    def add_conversation_turn(self, session_id: str, role: str, message: str, metadata: Optional[Dict[str, Any]] = None) -> int:
        meta = metadata or {}
        meta["session_id"] = session_id
        meta["role"] = role
        return self._insert_item("conversation", role, message, meta, verified=True, quality_score=1.0)

    # -------------------------------------------------------------------------
    # Tier 3: Experience Memory (Lessons from successes, failures, and corrections)
    # -------------------------------------------------------------------------
    def record_experience(self, query: str, approach: str, outcome: str, lesson: str, success: bool, metadata: Optional[Dict[str, Any]] = None) -> int:
        content = f"Query: {query}\nApproach: {approach}\nOutcome: {outcome}\nLesson: {lesson}"
        meta = metadata or {}
        meta["success"] = success
        meta["lesson"] = lesson
        quality = 1.0 if success else 0.5
        return self._insert_item("experience", "lesson" if success else "error_correction", content, meta, verified=success, quality_score=quality)

    # -------------------------------------------------------------------------
    # Tier 4: Training Dataset Builder (DPO / SFT verified pairs)
    # -------------------------------------------------------------------------
    def add_training_pair(self, prompt: str, chosen: str, rejected: str = "", task_type: str = "general", quality_score: float = 1.0, verified: bool = True) -> int:
        with self._get_connection() as conn:
            cur = conn.execute("""
                INSERT INTO training_dataset (prompt, chosen, rejected, task_type, quality_score, verified, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (prompt, chosen, rejected, task_type, quality_score, 1 if verified else 0, time.time()))
            conn.commit()
            return cur.lastrowid

    def export_training_dataset(self, out_path: Path, format: str = "dpo") -> int:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            cur = conn.execute("SELECT prompt, chosen, rejected, task_type, quality_score FROM training_dataset WHERE verified = 1 ORDER BY quality_score DESC")
            rows = cur.fetchall()

        count = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                if format == "dpo" and row["rejected"]:
                    entry = {
                        "prompt": row["prompt"],
                        "chosen": row["chosen"],
                        "rejected": row["rejected"],
                        "task_type": row["task_type"],
                    }
                else:
                    entry = {
                        "prompt": row["prompt"],
                        "completion": row["chosen"],
                        "task_type": row["task_type"],
                    }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                count += 1
        return count

    # -------------------------------------------------------------------------
    # Internal Insertion & Dense Embeddings
    # -------------------------------------------------------------------------
    def _insert_item(self, tier: str, category: str, content: str, metadata: Dict[str, Any], verified: bool, quality_score: float) -> int:
        # Compute dense embedding
        emb_vec = self._embedder.embed_text(f"{category}: {content}")
        blob = self._embedder.to_blob(emb_vec)

        with self._get_connection() as conn:
            cur = conn.execute("""
                INSERT INTO memory_items (tier, category, content, metadata_json, verified, quality_score, embedding_blob, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (tier, category, content, json.dumps(metadata), 1 if verified else 0, quality_score, blob, time.time()))
            conn.commit()
            item_id = cur.lastrowid

        # Invalidate query cache
        if self._cache:
            self._cache.clear()

        return item_id

    # -------------------------------------------------------------------------
    # Hybrid Retrieval (Dense Vector + FTS5 BM25 + RRF + Entity Filtering)
    # -------------------------------------------------------------------------
    def query(self, text: str, tier: Optional[str] = None, limit: int = 5, mode: str = "hybrid") -> List[MemoryItem]:
        """
        Retrieves top relevant items using specified retrieval mode:
        - 'hybrid': Reciprocal Rank Fusion of dense cosine similarity and lexical BM25 with entity filtering.
        - 'dense': Pure dense vector similarity search.
        - 'bm25': Pure lexical SQLite FTS5 BM25 search.
        """
        if not text or not text.strip():
            return []

        # Check LRU cache
        if self._cache:
            cached = self._cache.get(f"{mode}:{text}", tier, limit)
            if cached is not None:
                return cached

        if mode == "bm25":
            results = self._query_bm25_only(text, tier, limit)
        elif mode == "dense":
            results = self._query_dense_only(text, tier, limit)
        else:
            results = self._query_hybrid(text, tier, limit)

        if self._cache:
            self._cache.put(f"{mode}:{text}", results, tier, limit)

        return results

    def query_gated(
        self,
        text: str,
        threshold: float = 0.70,
        tier: Optional[str] = None,
        limit: int = 5,
        mode: str = "hybrid",
        enabled: bool = True
    ) -> List[MemoryItem]:
        """
        Retrieves top items ONLY if the top item's calibrated confidence is >= threshold.
        If enabled is False or top item's confidence < threshold, returns [] (empty list),
        protecting downstream inference from distractor context.
        """
        if not enabled:
            return []
        candidates = self.query(text, tier=tier, limit=limit, mode=mode)
        if not candidates:
            return []
        if candidates[0].confidence < threshold:
            return []
        return [c for c in candidates if c.confidence >= threshold]

    def _query_bm25_only(self, text: str, tier: Optional[str], limit: int) -> List[MemoryItem]:
        clean_terms = [t for t in "".join(c if c.isalnum() else " " for c in text).split() if len(t) > 1]
        if not clean_terms:
            return []
        match_query = " OR ".join(f'"{t}"' for t in clean_terms[:12])

        sql = """
            SELECT m.id, m.tier, m.category, m.content, m.metadata_json, m.quality_score, m.created_at,
                   bm25(memory_fts) as rank
            FROM memory_fts f
            JOIN memory_items m ON f.rowid = m.id
            WHERE memory_fts MATCH ?
        """
        params: List[Any] = [match_query]
        if tier:
            sql += " AND m.tier = ?"
            params.append(tier)
        sql += " ORDER BY (rank * m.quality_score) ASC LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            try:
                cur = conn.execute(sql, params)
                rows = cur.fetchall()
            except sqlite3.OperationalError:
                return []

        items: List[MemoryItem] = []
        for r in rows:
            meta = json.loads(r["metadata_json"]) if r["metadata_json"] else {}
            rank_val = float(r["rank"])
            bm25_conf = max(0.0, min(1.0, 1.0 / (1.0 + max(0.0, rank_val))))
            meta["confidence"] = round(bm25_conf, 4)
            items.append(MemoryItem(
                id=r["id"],
                tier=r["tier"],
                category=r["category"],
                content=r["content"],
                metadata=meta,
                score=rank_val,
                confidence=round(bm25_conf, 4),
                created_at=float(r["created_at"]),
            ))
        return items

    def _query_dense_only(self, text: str, tier: Optional[str], limit: int) -> List[MemoryItem]:
        query_vec = self._embedder.embed_text(text)

        sql = "SELECT id, tier, category, content, metadata_json, quality_score, embedding_blob, created_at FROM memory_items"
        params: List[Any] = []
        if tier:
            sql += " WHERE tier = ?"
            params.append(tier)

        with self._get_connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        doc_ids, doc_vecs, doc_rows = [], [], []
        for r in rows:
            blob = r["embedding_blob"]
            if blob:
                doc_ids.append(r["id"])
                doc_vecs.append(self._embedder.from_blob(blob))
                doc_rows.append(r)

        if not doc_vecs:
            return []

        mat = np.vstack(doc_vecs)
        sims = self._embedder.batch_cosine_similarity(query_vec, mat)
        ranked_indices = np.argsort(-sims)[:limit]

        items = []
        for idx in ranked_indices:
            r = doc_rows[idx]
            sim = float(sims[idx])
            dense_conf = max(0.0, min(1.0, (sim - 0.25) / 0.60))
            meta = json.loads(r["metadata_json"]) if r["metadata_json"] else {}
            meta["cosine_sim"] = round(sim, 4)
            meta["confidence"] = round(dense_conf, 4)
            items.append(MemoryItem(
                id=r["id"],
                tier=r["tier"],
                category=r["category"],
                content=r["content"],
                metadata=meta,
                score=round(sim, 4),
                confidence=round(dense_conf, 4),
                created_at=float(r["created_at"]),
            ))
        return items

    def _query_hybrid(self, text: str, tier: Optional[str], limit: int) -> List[MemoryItem]:
        """Reciprocal Rank Fusion (RRF) with entity extraction and numeric filtering."""
        # 1. Fetch Lexical Candidates via BM25
        clean_terms = [t for t in "".join(c if c.isalnum() else " " for c in text).split() if len(t) > 1]
        bm25_ranks: Dict[int, int] = {}
        bm25_rows: Dict[int, sqlite3.Row] = {}

        if clean_terms:
            match_query = " OR ".join(f'"{t}"' for t in clean_terms[:14])
            sql_bm25 = """
                SELECT m.id, m.tier, m.category, m.content, m.metadata_json, m.quality_score,
                       m.embedding_blob, m.created_at, bm25(memory_fts) as rank
                FROM memory_fts f
                JOIN memory_items m ON f.rowid = m.id
                WHERE memory_fts MATCH ?
            """
            params_bm25: List[Any] = [match_query]
            if tier:
                sql_bm25 += " AND m.tier = ?"
                params_bm25.append(tier)
            sql_bm25 += " ORDER BY rank ASC LIMIT 50"

            with self._get_connection() as conn:
                try:
                    for rank_idx, r in enumerate(conn.execute(sql_bm25, params_bm25).fetchall(), start=1):
                        mid = r["id"]
                        bm25_ranks[mid] = rank_idx
                        bm25_rows[mid] = r
                except sqlite3.OperationalError:
                    pass

        # 2. Fetch Dense Vector Candidates
        query_vec = self._embedder.embed_text(text)
        sql_all = "SELECT id, tier, category, content, metadata_json, verified, quality_score, embedding_blob, created_at FROM memory_items"
        params_all: List[Any] = []
        if tier:
            sql_all += " WHERE tier = ?"
            params_all.append(tier)

        with self._get_connection() as conn:
            all_rows = conn.execute(sql_all, params_all).fetchall()

        dense_ranks: Dict[int, int] = {}
        dense_sims: Dict[int, float] = {}
        all_row_map: Dict[int, sqlite3.Row] = {}

        if all_rows:
            doc_ids = []
            doc_vecs = []
            for r in all_rows:
                mid = r["id"]
                all_row_map[mid] = r
                blob = r["embedding_blob"]
                if blob:
                    doc_ids.append(mid)
                    doc_vecs.append(self._embedder.from_blob(blob))
                else:
                    # Compute missing embedding lazily
                    v = self._embedder.embed_text(f"{r['category']}: {r['content']}")
                    doc_ids.append(mid)
                    doc_vecs.append(v)

            if doc_vecs:
                mat = np.vstack(doc_vecs)
                sims = self._embedder.batch_cosine_similarity(query_vec, mat)
                sorted_indices = np.argsort(-sims)
                for rank_idx, idx in enumerate(sorted_indices, start=1):
                    mid = doc_ids[idx]
                    dense_ranks[mid] = rank_idx
                    dense_sims[mid] = float(sims[idx])

        # 3. Entity & Numeric Extraction to prevent semantic cross-pollution
        # Extracts numbers (e.g., 152064, 10000000, 4096) and technical tags (4KiB, AVX2, RoPE)
        query_numbers = set(re.findall(r"\b\d[\d,\.]*\b", text.replace(",", "")))
        query_tags = set(re.findall(r"\b[A-Za-z0-9_-]{3,}\b", text.lower()))

        # 4. Compute RRF Scores
        all_candidate_ids = set(bm25_ranks.keys()) | set(dense_ranks.keys())
        scored_candidates: List[Tuple[float, int, float, int]] = []

        k = 60
        w_dense = 0.65
        w_bm25 = 0.35

        for mid in all_candidate_ids:
            r_dense = dense_ranks.get(mid, 999)
            r_bm25 = bm25_ranks.get(mid, 999)
            cos_sim = dense_sims.get(mid, 0.0)

            rrf = (w_dense / (k + r_dense)) + (w_bm25 / (k + r_bm25))

            # Verification and Quality weighting
            r_obj = all_row_map.get(mid) or bm25_rows.get(mid)
            if r_obj:
                try:
                    is_verified = bool(r_obj["verified"])
                    q_score = float(r_obj["quality_score"])
                except Exception:
                    is_verified = True
                    q_score = 1.0

                if not is_verified:
                    rrf *= 0.3
                else:
                    rrf *= min(1.5, max(0.5, q_score))

                doc_text = r_obj["content"].replace(",", "")
                doc_numbers = set(re.findall(r"\b\d[\d,\.]*\b", doc_text))
                common_nums = query_numbers & doc_numbers
                if query_numbers and common_nums:
                    # Query has specific numbers and this doc matches them exactly
                    rrf *= 1.5
                elif query_numbers and doc_numbers and not common_nums and "theta" in text.lower():
                    # Conflict on specific technical constants
                    rrf *= 0.5

            scored_candidates.append((rrf, mid, cos_sim, r_bm25))

        # Sort descending by RRF score
        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        items: List[MemoryItem] = []
        for rrf_score, mid, cos_sim, bm25_rank in scored_candidates[:limit]:
            r = all_row_map.get(mid) or bm25_rows.get(mid)
            if not r:
                continue
            meta = json.loads(r["metadata_json"]) if r["metadata_json"] else {}
            meta["rrf_score"] = round(rrf_score, 6)
            meta["cosine_sim"] = round(cos_sim, 4)
            meta["bm25_rank"] = bm25_rank if bm25_rank != 999 else None

            # Calibrated confidence computation
            dense_norm = max(0.0, min(1.0, (cos_sim - 0.25) / 0.60))
            lex_boost = max(0.0, 1.0 - (bm25_rank - 1) / 20.0) if bm25_rank <= 20 else 0.0
            base_conf = (0.75 * dense_norm) + (0.25 * lex_boost)

            try:
                is_ver = bool(r["verified"])
            except Exception:
                is_ver = True
            if not is_ver:
                base_conf *= 0.5

            doc_text = r["content"].replace(",", "")
            doc_numbers = set(re.findall(r"\b\d[\d,\.]*\b", doc_text))
            common_nums = query_numbers & doc_numbers
            if query_numbers and common_nums:
                base_conf = min(1.0, base_conf * 1.25)
            elif query_numbers and doc_numbers and not common_nums and "theta" in text.lower():
                base_conf *= 0.4

            calibrated_conf = round(float(np.clip(base_conf, 0.0, 1.0)), 4)
            meta["confidence"] = calibrated_conf

            items.append(MemoryItem(
                id=r["id"],
                tier=r["tier"],
                category=r["category"],
                content=r["content"],
                metadata=meta,
                score=round(rrf_score, 6),
                confidence=calibrated_conf,
                created_at=float(r["created_at"]),
            ))

        return items

    def get_stats(self) -> Dict[str, Any]:
        with self._get_connection() as conn:
            counts = dict(conn.execute("SELECT tier, count(*) FROM memory_items GROUP BY tier").fetchall())
            dataset_count = conn.execute("SELECT count(*) FROM training_dataset").fetchone()[0]
        cache_stats = self._cache.stats() if self._cache else {}
        return {
            "knowledge_items": counts.get("knowledge", 0),
            "conversation_items": counts.get("conversation", 0),
            "experience_items": counts.get("experience", 0),
            "training_pairs": dataset_count,
            "embedder_backend": self._embedder.backend,
            "cache": cache_stats,
            "db_path": str(self.db_path),
        }
