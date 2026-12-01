import time
from collections.abc import Callable

from app.config import CACHE_TTL_SECONDS, EMBEDDING_CACHE_DIR, EMBEDDING_MODEL, EMBEDDING_NAMESPACE


class QueryCache:
    """Exact-match answer cache. Key is the stripped question."""

    def __init__(self, ttl_seconds: int, clock: Callable[[], float] | None = None):
        self.ttl_seconds = ttl_seconds
        self._clock = clock or time.time
        self._entries: dict[str, tuple[str, float]] = {}

    def get(self, question: str) -> str | None:
        key = question.strip()
        entry = self._entries.get(key)
        if entry is None:
            return None
        answer, stored_at = entry
        if self._clock() - stored_at >= self.ttl_seconds:
            del self._entries[key]
            return None
        return answer

    def set(self, question: str, answer: str) -> None:
        self._entries[question.strip()] = (answer, self._clock())


query_cache = QueryCache(ttl_seconds=CACHE_TTL_SECONDS)


def build_embeddings():
    from langchain_classic.embeddings.cache import CacheBackedEmbeddings
    from langchain_classic.storage import LocalFileStore
    from langchain_openai import OpenAIEmbeddings

    raw_embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return CacheBackedEmbeddings.from_bytes_store(
        underlying_embeddings=raw_embeddings,
        document_embedding_cache=LocalFileStore(EMBEDDING_CACHE_DIR),
        namespace=EMBEDDING_NAMESPACE,
    )
