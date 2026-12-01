import threading
import time

from app.config import MAX_QUESTION_TOKENS, RATE_LIMIT


def estimate_tokens(text):
    # Approximation from monitoring.py, not a hard tokenizer guarantee.
    return len(text.split()) * 4 // 3


def check_question(question: str) -> str | None:
    if not question or not question.strip():
        return "Please ask a question."
    if estimate_tokens(question) > MAX_QUESTION_TOKENS:
        return "Question exceeds the estimated token budget."
    return None


class RateLimiter:
    """Sliding window of call timestamps for one process."""

    def __init__(self, max_calls: int, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, user_id: str, now: float | None = None) -> str | None:
        if now is None:
            now = time.time()
        with self._lock:
            cutoff = now - self.window_seconds
            recent = [stamp for stamp in self._hits.get(user_id, []) if stamp > cutoff]
            if len(recent) >= self.max_calls:
                self._hits[user_id] = recent
                return "Rate limit exceeded. Try again later."
            recent.append(now)
            self._hits[user_id] = recent
            return None


rate_limiter = RateLimiter(max_calls=RATE_LIMIT, window_seconds=60)


def check_rate_limit(user_id: str, now: float | None = None) -> str | None:
    return rate_limiter.check(user_id, now=now)
