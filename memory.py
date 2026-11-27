"""Persistent SQLite memory store with fast local BM25 + TF-IDF retrieval."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "you", "your", "about", "explain", "tell", "me", "give", "between",
})


def normalize_query(text: str) -> str:
    """Normalize query text for deterministic cache keys and matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return " ".join(cleaned.split())


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text into lowercase alphanumeric terms."""
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    if not remove_stopwords:
        return tokens
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered if filtered else tokens


@dataclass
class MemoryEntry:
    id: int
    query_norm: str
    query_text: str
    answer_text: str
    snippet: str
    url: str
    domain: str
    title: str
    reliability_score: float
    source_count: int
    consensus_score: float
    created_at: float
    updated_at: float
    access_count: int
    last_accessed_at: float
    positive_feedback: int
    negative_feedback: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryMatch:
    entry: MemoryEntry
    similarity: float
    bm25_score: float
    freshness: float
    feedback_ratio: float
    combined_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry": self.entry.to_dict(),
            "similarity": round(self.similarity, 4),
            "bm25_score": round(self.bm25_score, 4),
            "freshness": round(self.freshness, 4),
            "feedback_ratio": round(self.feedback_ratio, 4),
            "combined_score": round(self.combined_score, 4),
        }


class MemoryStore:
    """Thread-safe SQLite persistent memory, episode log, and RL state store."""

    def __init__(self, db_path: str = "agent_memory.db") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_norm TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    answer_text TEXT NOT NULL,
                    snippet TEXT NOT NULL,
                    url TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    title TEXT NOT NULL,
                    reliability_score REAL NOT NULL DEFAULT 0.5,
                    source_count INTEGER NOT NULL DEFAULT 1,
                    consensus_score REAL NOT NULL DEFAULT 0.5,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 1,
                    last_accessed_at REAL NOT NULL,
                    positive_feedback INTEGER NOT NULL DEFAULT 0,
                    negative_feedback INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(query_norm, url)
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_query_norm ON memories(query_norm);"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    query_text TEXT NOT NULL,
                    resolved_query TEXT NOT NULL DEFAULT '',
                    state_json TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reward REAL NOT NULL,
                    reward_breakdown_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    confidence REAL NOT NULL,
                    consensus_score REAL NOT NULL,
                    feedback INTEGER NOT NULL DEFAULT 0,
                    answer_preview TEXT NOT NULL,
                    full_answer TEXT NOT NULL DEFAULT '',
                    sources_json TEXT NOT NULL
                );
                """
            )
            cols = {
                str(r["name"])
                for r in cur.execute("PRAGMA table_info(episodes);").fetchall()
            }
            if "resolved_query" not in cols:
                cur.execute(
                    "ALTER TABLE episodes ADD COLUMN resolved_query TEXT NOT NULL DEFAULT '';"
                )
            if "full_answer" not in cols:
                cur.execute(
                    "ALTER TABLE episodes ADD COLUMN full_answer TEXT NOT NULL DEFAULT '';"
                )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def reset(self) -> None:
        """Clear all stored memories, episodes, and learned RL weights."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM memories;")
            cur.execute("DELETE FROM episodes;")
            cur.execute("DELETE FROM policy_state;")
            self._conn.commit()

    def upsert_memory(
        self,
        query_text: str,
        answer_text: str,
        snippet: str,
        url: str,
        domain: str,
        title: str,
        reliability_score: float,
        source_count: int = 1,
        consensus_score: float = 0.5,
    ) -> int:
        """Insert or refresh a learned web-grounded memory record."""
        now = time.time()
        q_norm = normalize_query(query_text)
        rel = max(0.05, min(1.0, float(reliability_score)))
        cons = max(0.0, min(1.0, float(consensus_score)))

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO memories (
                    query_norm, query_text, answer_text, snippet, url, domain, title,
                    reliability_score, source_count, consensus_score,
                    created_at, updated_at, access_count, last_accessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(query_norm, url) DO UPDATE SET
                    query_text = excluded.query_text,
                    answer_text = excluded.answer_text,
                    snippet = excluded.snippet,
                    domain = excluded.domain,
                    title = excluded.title,
                    reliability_score = (memories.reliability_score * 0.4) + (excluded.reliability_score * 0.6),
                    source_count = MAX(memories.source_count, excluded.source_count),
                    consensus_score = MAX(memories.consensus_score, excluded.consensus_score),
                    updated_at = excluded.updated_at,
                    access_count = memories.access_count + 1,
                    last_accessed_at = excluded.last_accessed_at
                """,
                (
                    q_norm,
                    query_text.strip(),
                    answer_text.strip(),
                    snippet.strip(),
                    url.strip(),
                    domain.strip(),
                    title.strip(),
                    rel,
                    int(source_count),
                    cons,
                    now,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            cur.execute(
                "SELECT id FROM memories WHERE query_norm = ? AND url = ?",
                (q_norm, url.strip()),
            )
            row = cur.fetchone()
            return int(row["id"]) if row else 0

    def _row_to_entry(self, row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            id=int(row["id"]),
            query_norm=str(row["query_norm"]),
            query_text=str(row["query_text"]),
            answer_text=str(row["answer_text"]),
            snippet=str(row["snippet"]),
            url=str(row["url"]),
            domain=str(row["domain"]),
            title=str(row["title"]),
            reliability_score=float(row["reliability_score"]),
            source_count=int(row["source_count"]),
            consensus_score=float(row["consensus_score"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            access_count=int(row["access_count"]),
            last_accessed_at=float(row["last_accessed_at"]),
            positive_feedback=int(row["positive_feedback"]),
            negative_feedback=int(row["negative_feedback"]),
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        record_access: bool = False,
        half_life_seconds: float = 7 * 86400.0,
    ) -> List[MemoryMatch]:
        """Rank persistent memories using BM25 + exact-query bonus + freshness + reliability."""
        q_norm = normalize_query(query)
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        with self._lock:
            rows = self._conn.execute("SELECT * FROM memories").fetchall()

        if not rows:
            return []

        entries = [self._row_to_entry(r) for r in rows]
        docs_tokens: List[List[str]] = []
        doc_freqs: Counter[str] = Counter()

        for entry in entries:
            combined_text = f"{entry.query_text} {entry.title} {entry.answer_text} {entry.snippet}"
            dtoks = tokenize(combined_text)
            docs_tokens.append(dtoks)
            for term in set(dtoks):
                doc_freqs[term] += 1

        num_docs = len(entries)
        avg_dl = sum(len(d) for d in docs_tokens) / max(1, num_docs)
        k1 = 1.5
        b = 0.75
        q_set = set(q_tokens)
        now = time.time()

        # Max theoretical BM25 for this query to normalize similarity to [0, 1]
        max_idf_sum = 0.0
        for term in q_set:
            df = doc_freqs.get(term, 0)
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            max_idf_sum += idf * (k1 + 1.0)
        max_idf_sum = max(max_idf_sum, 1e-6)

        matches: List[MemoryMatch] = []
        for entry, dtoks in zip(entries, docs_tokens):
            dl = len(dtoks)
            if dl == 0:
                continue
            tf_counts = Counter(dtoks)
            bm25 = 0.0
            matched_terms = 0
            for term in q_set:
                tf = tf_counts.get(term, 0)
                if tf == 0:
                    continue
                matched_terms += 1
                df = doc_freqs.get(term, 0)
                idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                bm25 += idf * ((tf * (k1 + 1.0)) / denom)

            if bm25 <= 0.0 and entry.query_norm != q_norm:
                continue

            # Compute normalized lexical similarity
            query_entry_tokens = set(tokenize(entry.query_text))
            query_jaccard = (
                len(q_set & query_entry_tokens) / max(1, len(q_set | query_entry_tokens))
            )
            term_coverage = matched_terms / max(1, len(q_set))
            bm25_norm = min(1.0, bm25 / max_idf_sum)

            title_tokens = set(tokenize(entry.title))
            title_overlap = len(q_set & title_tokens) / max(1, len(q_set))

            if entry.query_norm == q_norm:
                similarity = 1.0
            else:
                raw_sim = 0.40 * bm25_norm + 0.25 * term_coverage + 0.25 * query_jaccard + 0.10 * title_overlap
                similarity = min(0.98, raw_sim * (0.45 + 0.55 * term_coverage))
                # Prevent single generic words in answer bodies (e.g. "name", "use") from triggering a false cache hit
                if query_jaccard == 0.0 and title_overlap == 0.0:
                    similarity = min(similarity, 0.32)

            age_seconds = max(0.0, now - entry.updated_at)
            freshness = math.exp(-math.log(2.0) * age_seconds / max(60.0, half_life_seconds))

            # Smoothed Bayesian feedback score in [0, 1], neutral prior = 0.70
            total_fb = entry.positive_feedback + entry.negative_feedback
            feedback_ratio = (entry.positive_feedback + 1.4) / (total_fb + 2.0)

            combined = (
                0.55 * similarity
                + 0.20 * entry.reliability_score
                + 0.15 * feedback_ratio
                + 0.10 * freshness
            )

            matches.append(
                MemoryMatch(
                    entry=entry,
                    similarity=similarity,
                    bm25_score=bm25,
                    freshness=freshness,
                    feedback_ratio=feedback_ratio,
                    combined_score=combined,
                )
            )

        matches.sort(key=lambda m: (m.combined_score, m.similarity), reverse=True)
        top_matches = matches[:top_k]

        if record_access and top_matches:
            ids = [m.entry.id for m in top_matches]
            with self._lock:
                placeholders = ",".join("?" for _ in ids)
                self._conn.execute(
                    f"""
                    UPDATE memories
                    SET access_count = access_count + 1, last_accessed_at = ?
                    WHERE id IN ({placeholders})
                    """,
                    [now, *ids],
                )
                self._conn.commit()

        return top_matches

    def record_episode(
        self,
        query_text: str,
        state_vector: List[float],
        action: str,
        reward: float,
        reward_breakdown: Dict[str, float],
        latency_ms: float,
        cache_hit: bool,
        confidence: float,
        consensus_score: float,
        answer_preview: str,
        sources: List[Dict[str, Any]],
        resolved_query: str = "",
    ) -> int:
        """Persist a single RL episode (State, Action, Reward, Telemetry)."""
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO episodes (
                    timestamp, query_text, resolved_query, state_json, action, reward,
                    reward_breakdown_json, latency_ms, cache_hit, confidence,
                    consensus_score, feedback, answer_preview, full_answer, sources_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    now,
                    query_text,
                    resolved_query or query_text,
                    json.dumps([round(v, 5) for v in state_vector]),
                    action,
                    float(reward),
                    json.dumps(reward_breakdown),
                    float(latency_ms),
                    1 if cache_hit else 0,
                    float(confidence),
                    float(consensus_score),
                    answer_preview[:400],
                    answer_preview,
                    json.dumps(sources),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def get_episode(self, episode_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE id = ?", (episode_id,)
            ).fetchone()
        if not row:
            return None
        return self._episode_row_to_dict(row)

    def update_episode_feedback(self, episode_id: int, rating: int, new_reward: float, breakdown: Dict[str, float]) -> None:
        """Update episode feedback (+1 / -1) and adjust associated memory reliability."""
        with self._lock:
            row = self._conn.execute(
                "SELECT query_text, sources_json FROM episodes WHERE id = ?",
                (episode_id,),
            ).fetchone()
            self._conn.execute(
                """
                UPDATE episodes
                SET feedback = ?, reward = ?, reward_breakdown_json = ?
                WHERE id = ?
                """,
                (rating, float(new_reward), json.dumps(breakdown), episode_id),
            )
            if row:
                q_norm = normalize_query(str(row["query_text"]))
                try:
                    sources = json.loads(row["sources_json"])
                except json.JSONDecodeError:
                    sources = []
                urls = [s.get("url", "") for s in sources if s.get("url")]
                if rating > 0:
                    self._conn.execute(
                        """
                        UPDATE memories
                        SET positive_feedback = positive_feedback + 1,
                            reliability_score = MIN(1.0, reliability_score + 0.06)
                        WHERE query_norm = ?
                        """,
                        (q_norm,),
                    )
                elif rating < 0:
                    self._conn.execute(
                        """
                        UPDATE memories
                        SET negative_feedback = negative_feedback + 1,
                            reliability_score = MAX(0.10, reliability_score - 0.14)
                        WHERE query_norm = ?
                        """,
                        (q_norm,),
                    )
                if urls:
                    placeholders = ",".join("?" for _ in urls)
                    if rating > 0:
                        self._conn.execute(
                            f"UPDATE memories SET positive_feedback = positive_feedback + 1 WHERE url IN ({placeholders}) AND query_norm != ?",
                            [*urls, q_norm],
                        )
                    elif rating < 0:
                        self._conn.execute(
                            f"UPDATE memories SET negative_feedback = negative_feedback + 1 WHERE url IN ({placeholders}) AND query_norm != ?",
                            [*urls, q_norm],
                        )
            self._conn.commit()

    def save_policy_state(self, key: str, value: Any) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO policy_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), now),
            )
            self._conn.commit()

    def load_policy_state(self, key: str) -> Optional[Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT value_json FROM policy_state WHERE key = ?", (key,)
            ).fetchone()
        if not row:
            return None
        return json.loads(row["value_json"])

    def _episode_row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        resolved = ""
        full_ans = ""
        try:
            resolved = str(row["resolved_query"] or "")
        except (IndexError, KeyError):
            resolved = ""
        try:
            full_ans = str(row["full_answer"] or "")
        except (IndexError, KeyError):
            full_ans = ""
        preview = str(row["answer_preview"])
        return {
            "id": int(row["id"]),
            "timestamp": float(row["timestamp"]),
            "query_text": str(row["query_text"]),
            "resolved_query": resolved or str(row["query_text"]),
            "state": json.loads(row["state_json"]),
            "action": str(row["action"]),
            "reward": round(float(row["reward"]), 4),
            "reward_breakdown": json.loads(row["reward_breakdown_json"]),
            "latency_ms": round(float(row["latency_ms"]), 2),
            "cache_hit": bool(row["cache_hit"]),
            "confidence": round(float(row["confidence"]), 4),
            "consensus_score": round(float(row["consensus_score"]), 4),
            "feedback": int(row["feedback"]),
            "answer_preview": full_ans or preview,
            "sources": json.loads(row["sources_json"]),
        }

    def search_episodes(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search saved conversation episodes locally for offline fallback."""
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return []
        episodes = self.list_episodes(limit=250)
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ep in episodes:
            text = f"{ep.get('query_text', '')} {ep.get('resolved_query', '')} {ep.get('answer_preview', '')}"
            e_tokens = set(tokenize(text))
            if not e_tokens:
                continue
            overlap = len(q_tokens & e_tokens)
            if overlap == 0:
                continue
            q_part = len(q_tokens & set(tokenize(str(ep.get("resolved_query") or ep.get("query_text") or ""))))
            score = (0.65 * (overlap / len(q_tokens))) + (0.35 * (q_part / len(q_tokens)))
            if float(ep.get("confidence", 0.0)) >= 0.35:
                scored.append((score, ep))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [{**ep, "match_score": round(sc, 4)} for sc, ep in scored[:top_k]]

    def list_memories(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_entry(r).to_dict() for r in rows]

    def list_episodes(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM episodes ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._episode_row_to_dict(r) for r in rows]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            mem_row = self._conn.execute(
                """
                SELECT COUNT(*) AS count,
                       COALESCE(AVG(reliability_score), 0.0) AS avg_reliability,
                       COALESCE(SUM(access_count), 0) AS total_accesses
                FROM memories
                """
            ).fetchone()
            ep_row = self._conn.execute(
                """
                SELECT COUNT(*) AS count,
                       COALESCE(AVG(reward), 0.0) AS avg_reward,
                       COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                       COALESCE(SUM(cache_hit), 0) AS cache_hits
                FROM episodes
                """
            ).fetchone()
            action_rows = self._conn.execute(
                """
                SELECT action,
                       COUNT(*) AS count,
                       AVG(reward) AS avg_reward,
                       AVG(latency_ms) AS avg_latency_ms
                FROM episodes
                GROUP BY action
                """
            ).fetchall()

        ep_count = int(ep_row["count"]) if ep_row else 0
        cache_hits = int(ep_row["cache_hits"]) if ep_row else 0

        return {
            "total_memories": int(mem_row["count"]) if mem_row else 0,
            "avg_memory_reliability": round(float(mem_row["avg_reliability"]), 4) if mem_row else 0.0,
            "total_memory_accesses": int(mem_row["total_accesses"]) if mem_row else 0,
            "total_episodes": ep_count,
            "avg_reward": round(float(ep_row["avg_reward"]), 4) if ep_row else 0.0,
            "avg_latency_ms": round(float(ep_row["avg_latency_ms"]), 2) if ep_row else 0.0,
            "cache_hit_rate": round(cache_hits / max(1, ep_count), 4),
            "action_breakdown": {
                str(r["action"]): {
                    "count": int(r["count"]),
                    "avg_reward": round(float(r["avg_reward"]), 4),
                    "avg_latency_ms": round(float(r["avg_latency_ms"]), 2),
                }
                for r in action_rows
            },
        }
