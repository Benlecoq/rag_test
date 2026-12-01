import time

from app.agent import ask, create_retrievers
from app.cache import build_embeddings, query_cache
from app.models import Result
from app.monitoring import metrics
from app.security import check_question, check_rate_limit, estimate_tokens


def build():
    embeddings = build_embeddings()
    return create_retrievers(embeddings)


def answer(question: str, user_id: str, semantic, bm25) -> Result:
    limited = check_rate_limit(user_id)
    if limited:
        return Result(answer=limited, sources=[], from_cache=False)

    rejection = check_question(question)
    if rejection:
        return Result(answer=rejection, sources=[], from_cache=False)

    started = time.time()
    cached = query_cache.get(question)
    if cached is not None:
        metrics.record_request(
            latency_ms=(time.time() - started) * 1000,
            input_tokens=estimate_tokens(question),
            output_tokens=estimate_tokens(cached),
            error=False,
            cache_hit=True,
        )
        return Result(answer=cached, sources=[], from_cache=True)

    result = ask(question, user_id, semantic, bm25, cache_hit=False)
    if result.sources:
        query_cache.set(question, result.answer)
    return result
