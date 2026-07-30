"""Two-tier cache store.

Tier 1 (exact): dict keyed by the exact key. O(1).
Tier 2 (semantic): per-PARTITION brute-force cosine index over final-user-
message embeddings. Partitions are small (one tenant x model x context), so
exact brute-force search is both fast enough and free of ANN recall noise --
which matters here because the threshold IS the correctness knob and we do
not want approximate search adding unmeasured error on top of it.

Both tiers share the entry map, so TTL expiry and invalidation are enforced
in one place.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class CacheEntry:
    exact_key: str
    partition: str
    question: str            # normalized final user message
    response: dict           # full (non-streaming form) upstream response
    usage: dict              # upstream-reported token usage at store time
    model: str
    tenant: str
    tag: str                 # caller-supplied opaque tag (used by replay eval)
    created_at: float
    expires_at: float
    embedding: Optional[np.ndarray] = None
    hits: int = 0


@dataclass
class _Partition:
    vectors: list[np.ndarray] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)

    def matrix(self) -> Optional[np.ndarray]:
        if not self.vectors:
            return None
        return np.vstack(self.vectors)


@dataclass
class SemanticMatch:
    entry: CacheEntry
    similarity: float


class CacheStore:
    def __init__(self, ttl_seconds: float = 3600.0, max_entries: int = 100_000):
        self._entries: dict[str, CacheEntry] = {}
        self._partitions: dict[str, _Partition] = {}
        self._lock = threading.Lock()
        self.ttl = ttl_seconds
        self.max_entries = max_entries

    # -- helpers -------------------------------------------------------
    def _alive(self, e: Optional[CacheEntry], now: float) -> Optional[CacheEntry]:
        if e is None or e.expires_at < now:
            return None
        return e

    # -- exact tier ----------------------------------------------------
    def get_exact(self, key: str) -> Optional[CacheEntry]:
        now = time.time()
        with self._lock:
            e = self._alive(self._entries.get(key), now)
            if e:
                e.hits += 1
            return e

    # -- semantic tier -------------------------------------------------
    def get_semantic(
        self, partition: str, query_vec: np.ndarray, threshold: float
    ) -> Optional[SemanticMatch]:
        now = time.time()
        with self._lock:
            part = self._partitions.get(partition)
            if part is None:
                return None
            mat = part.matrix()
            if mat is None:
                return None
            sims = mat @ query_vec
            order = np.argsort(sims)[::-1]
            for idx in order:
                sim = float(sims[idx])
                if sim < threshold:
                    return None  # sorted: nothing further can pass
                e = self._alive(self._entries.get(part.keys[idx]), now)
                if e is not None:
                    e.hits += 1
                    return SemanticMatch(entry=e, similarity=sim)
            return None

    # -- writes --------------------------------------------------------
    def put(self, entry: CacheEntry) -> None:
        with self._lock:
            if entry.exact_key in self._entries:
                # refresh response/TTL; the vector is already indexed
                old = self._entries[entry.exact_key]
                entry.hits = old.hits
                entry.embedding = old.embedding
                self._entries[entry.exact_key] = entry
                return
            if len(self._entries) >= self.max_entries:
                self._evict_oldest()
            self._entries[entry.exact_key] = entry
            if entry.embedding is not None:
                part = self._partitions.setdefault(entry.partition, _Partition())
                part.vectors.append(entry.embedding)
                part.keys.append(entry.exact_key)

    def _evict_oldest(self) -> None:
        # simple oldest-created eviction; fine at demo scale
        oldest = min(self._entries.values(), key=lambda e: e.created_at)
        self._remove(oldest.exact_key)

    def _remove(self, key: str) -> None:
        e = self._entries.pop(key, None)
        if e is None:
            return
        part = self._partitions.get(e.partition)
        if part and key in part.keys:
            i = part.keys.index(key)
            part.keys.pop(i)
            part.vectors.pop(i)

    # -- invalidation ---------------------------------------------------
    def flush_tenant(self, tenant: str) -> int:
        with self._lock:
            dead = [k for k, e in self._entries.items() if e.tenant == tenant]
            for k in dead:
                self._remove(k)
            return len(dead)

    def flush_keys(self, keys: list[str]) -> int:
        with self._lock:
            n = 0
            for k in list(keys):
                if k in self._entries:
                    self._remove(k)
                    n += 1
            return n

    def flush_all(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            self._partitions.clear()
            return n

    def purge_expired(self) -> int:
        now = time.time()
        with self._lock:
            dead = [k for k, e in self._entries.items() if e.expires_at < now]
            for k in dead:
                self._remove(k)
            return len(dead)

    def stats(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._entries),
                "partitions": len(self._partitions),
            }
