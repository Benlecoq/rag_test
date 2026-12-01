import hashlib
import time
from typing import Optional


def _cosine(left: list[float], right: list[float]) -> float:
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for x, y in zip(left, right):
        dot += x * y
        left_norm += x * x
        right_norm += y * y
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / ((left_norm ** 0.5) * (right_norm ** 0.5))


class ResponseCache:
    """
    In-memory response cache with TTL (time-to-live).

    In production, replace this with Redis for:
    - Persistence across restarts
    - Shared cache across multiple instances
    - Built-in TTL management
    """

    def __init__(self, ttl_seconds: int = 300):
        self.ttl = ttl_seconds
        self._cache: dict[str, dict] = {}
        self._hits = 0
        self._misses = 0

    def _make_key(self, query: str) -> str:
        """Create a cache key from the normalized query."""
        normalized = query.lower().strip()
        return hashlib.sha256(normalized.encode()).hexdigest()

    def _lookup(self, query: str) -> Optional[dict]:
        """Return a live entry. Does not change hit counters."""
        key = self._make_key(query)
        entry = self._cache.get(key)
        if entry is None:
            return None
        if time.time() - entry["timestamp"] >= self.ttl:
            del self._cache[key]
            return None
        return entry

    def get(self, query: str) -> Optional[str]:
        """
        Get cached response if it exists and hasn't expired.
        Returns None on cache miss.
        """
        entry = self._lookup(query)
        if entry is None:
            self._misses += 1
            return None
        self._hits += 1
        return entry["response"]

    def lookup(self, query: str) -> Optional[dict]:
        """Same as get, but returns the whole entry and does not count the hit."""
        return self._lookup(query)

    def mark(self, hit: bool) -> None:
        if hit:
            self._hits += 1
        else:
            self._misses += 1

    def get_similar(self, embedding: list[float], threshold: float = 0.95) -> Optional[dict]:
        """Return a cached entry whose query embedding is at least `threshold` similar."""
        best = None
        best_score = threshold
        now = time.time()
        for entry in self._cache.values():
            stored = entry.get("embedding")
            if not stored:
                continue
            if now - entry["timestamp"] >= self.ttl:
                continue
            score = _cosine(embedding, stored)
            if score >= best_score:
                best = entry
                best_score = score
        return best

    def set(
        self,
        query: str,
        response: str,
        metadata: dict | None = None,
        embedding: list[float] | None = None,
    ) -> None:
        """Cache a response. Extra fields are kept when a later call omits them."""
        key = self._make_key(query)
        entry = self._cache.get(key, {})
        entry.update({
            "response": response,
            "timestamp": time.time(),
            "query": query,
        })
        if metadata is not None:
            entry["metadata"] = metadata
        if embedding is not None:
            entry["embedding"] = embedding
        self._cache[key] = entry
        self._trim_semantic()

    def _trim_semantic(self) -> None:
        semantic = [entry for entry in self._cache.values() if entry.get("embedding")]
        if len(semantic) <= 100:
            return
        semantic.sort(key=lambda entry: entry["timestamp"])
        for entry in semantic[:-100]:
            entry.pop("embedding", None)

    @property
    def stats(self) -> dict:
        """Cache performance statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0

        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{hit_rate:.1%}",
            "cached_entries": len(self._cache),
        }
