"""Bounded retries and a circuit breaker for the primary model.

Permanent failures are not retried. Transient failures wait with exponential
backoff and a little jitter, then the graph falls through to the fallback model.
"""

import random
import time


_TRANSIENT_NAMES = (
    "timeout",
    "ratelimit",
    "rate_limit",
    "connection",
    "internalserver",
    "serviceunavailable",
    "apiconnection",
    "overloaded",
)
_TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}


def transient_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    if any(part in name for part in _TRANSIENT_NAMES):
        return True
    text = str(exc).lower()
    if "timed out" in text or "timeout" in text or "rate limit" in text:
        return True
    status = getattr(exc, "status_code", None)
    return status in _TRANSIENT_STATUS


class CircuitBreaker:
    """Opens after repeated primary-model failures and closes again after a cool-down."""

    def __init__(self, failure_limit: int = 5, reset_seconds: float = 30):
        self.failure_limit = failure_limit
        self.reset_seconds = reset_seconds
        self.failures = 0
        self.opened_at = 0.0

    @property
    def open(self) -> bool:
        if self.failures < self.failure_limit:
            return False
        if time.time() - self.opened_at >= self.reset_seconds:
            self.failures = 0
            self.opened_at = 0.0
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = 0.0

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_limit and self.opened_at == 0.0:
            self.opened_at = time.time()


def call_with_backoff(fn, max_retries: int, base_delay: float = 0.4, sleep=time.sleep):
    """Call fn. On a transient error, wait and try again up to max_retries times."""
    attempts = max(1, int(max_retries))
    delay = base_delay
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if not transient_error(exc) or attempt == attempts - 1:
                raise
            jitter = random.random() * delay * 0.25
            sleep(min(delay + jitter, 8))
            delay = min(delay * 2, 8)
