import asyncio
import time
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from langsmith import traceable
from dotenv import load_dotenv

from app.config import get_settings
from app.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    MetricsResponse,
    ErrorResponse,
    IngestResponse,
    DocumentListResponse,
)
from app.security import SecurityPipeline
from app.cache import ResponseCache
from app.monitoring import get_logger, MetricsCollector, RequestTimer
from app.agent import ProductionAgent
from app.retrieval import RetrievalUnavailable, estimate_tokens, resolve_upload

load_dotenv()


# === Global Components ===

security: SecurityPipeline = None
cache: ResponseCache = None
metrics: MetricsCollector = None
agent: ProductionAgent = None
logger = get_logger()


# === Lifespan (startup/shutdown) ===

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize all components on startup, clean up on shutdown.
    This is the modern FastAPI pattern (replaces @app.on_event).
    """
    global security, cache, metrics, agent

    settings = get_settings()

    logger.info(
        "Starting production API...",
        extra={
            "extra_data": {
                "environment": settings.app_env,
                "primary_model": settings.primary_model,
                "tracing_enabled": settings.langchain_tracing_v2,
            }
        },
    )

    # Initialize components
    security = SecurityPipeline()
    cache = ResponseCache(ttl_seconds=settings.cache_ttl_seconds)
    metrics = MetricsCollector()
    agent = ProductionAgent()

    logger.info(
        "All components initialized. Ready to serve requests.",
        extra={"extra_data": {"retrieval": agent.corpus.ready, "documents": agent.corpus.document_count}},
    )

    yield  # App is running

    # Shutdown
    logger.info(
        "Shutting down...",
        extra={"extra_data": metrics.summary},
    )


# === Rate Limiter Setup ===

limiter = Limiter(key_func=get_remote_address)


# === FastAPI App ===

app = FastAPI(
    title="Production LangGraph API",
    description="A production-ready chat API with security, caching, and observability.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter


# === Exception Handlers ===

@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):

    logger.warning(
        "Rate limit exceeded",
        extra={
            "extra_data": {
                "client": get_remote_address(request),
            }
        },
    )

    return JSONResponse(
        status_code=429,
        content={
            "error": "Rate limit exceeded",
            "detail": "Too many requests. Please slow down.",
        },
    )


# ============================================================
# ENDPOINTS
# ============================================================

@app.post("/chat", response_model=ChatResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="chat_endpoint")
async def chat(request: Request, body: ChatRequest):
    """
    Main chat endpoint.

    Flow:
    1. Security check (injection + PII masking)
    2. Cache lookup
    3. LangGraph agent invoke (if cache miss)
    4. Output validation
    5. Cache store
    6. Return response
    """

    with RequestTimer() as timer:
        security_notes = []

        # ---- Step 1: Security Check ----

        is_allowed, cleaned_message, notes = security.check_input(
            body.message
        )

        security_notes.extend(notes)

        if not is_allowed:
            logger.warning(
                "Request blocked by security",
                extra={
                    "extra_data": {
                        "reason": notes,
                        "thread_id": body.thread_id,
                    }
                },
            )

            metrics.record_request(
                latency_ms=0,
                error=True,
            )

            raise HTTPException(
                status_code=400,
                detail="Your message was blocked by our security filters.",
            )

        # ---- Step 2: Cache Lookup ----

        if estimate_tokens(cleaned_message) > get_settings().max_question_tokens:
            metrics.record_request(latency_ms=0, error=True)
            return ChatResponse(
                response="Question exceeds the estimated token budget.",
                thread_id=body.thread_id,
                model_used="retrieval",
                cached=False,
                processing_time_ms=0,
            )

        cached_record = cache.lookup(cleaned_message)
        query_embedding = None

        if cached_record is None and agent.corpus.ready:
            try:
                query_embedding = await asyncio.to_thread(
                    agent.corpus.embed_query, cleaned_message
                )
            except Exception as e:
                logger.error(
                    f"Query embedding failed: {e}",
                    extra={"extra_data": {"thread_id": body.thread_id}},
                )
                metrics.record_request(latency_ms=0, error=True)
                raise HTTPException(
                    status_code=503,
                    detail="Couldn't embed the question. Check the model API and try again.",
                )
            cached_record = cache.get_similar(query_embedding)

        if cached_record is not None:
            cache.mark(hit=True)
            metadata = cached_record.get("metadata") or {}

            metrics.record_request(
                latency_ms=0,
                cache_hit=True,
            )

            logger.info(
                "Cache hit",
                extra={
                    "extra_data": {
                        "thread_id": body.thread_id,
                        "cache_hit": True,
                    }
                },
            )

            return ChatResponse(
                response=cached_record["response"],
                thread_id=body.thread_id,
                model_used="cache",
                cached=True,
                sources=metadata.get("sources") or [],
                chunks=metadata.get("chunks") or [],
                keyword_heavy=bool(metadata.get("keyword_heavy")),
                weights=metadata.get("weights") or [],
                processing_time_ms=0,
            )

        cache.mark(hit=False)

        # ---- Step 3: Invoke LangGraph Agent ----

        try:
            result = await asyncio.to_thread(
                agent.invoke,
                cleaned_message,
                body.use_multi_query,
                body.use_compression,
            )

        except RetrievalUnavailable as e:
            metrics.record_request(latency_ms=0, error=True)
            raise HTTPException(status_code=503, detail=str(e))

        except Exception as e:

            logger.error(
                f"Agent invocation failed: {e}",
                extra={
                    "extra_data": {
                        "thread_id": body.thread_id,
                        "error": str(e),
                    }
                },
            )

            metrics.record_request(
                latency_ms=0,
                error=True,
            )

            raise HTTPException(
                status_code=500,
                detail="An error occurred while processing your request.",
            )

        response_text = result["response"]
        model_used = result["model_used"]

        # ---- Step 4: Output Validation ----

        validated_response, output_warnings = security.check_output(
            response_text
        )

        security_notes.extend(output_warnings)

        # ---- Step 5: Cache Store ----

        if model_used != "error_handler":
            cache.set(
                cleaned_message,
                validated_response,
                metadata={
                    "sources": result.get("sources") or [],
                    "chunks": result.get("chunks") or [],
                    "keyword_heavy": bool(result.get("keyword_heavy")),
                    "weights": result.get("weights") or [],
                },
                embedding=query_embedding if result.get("sources") else None,
            )

    # ---- Step 6: Log & Record Metrics ----

    input_tokens = int(len(cleaned_message.split()) * 1.3)
    output_tokens = int(len(validated_response.split()) * 1.3)

    metrics.record_request(
        latency_ms=timer.elapsed_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit=False,
    )

    if security_notes:
        logger.warning(
            "Security notes",
            extra={
                "extra_data": {
                    "thread_id": body.thread_id,
                    "notes": security_notes,
                }
            },
        )

    logger.info(
        "Request completed",
        extra={
            "extra_data": {
                "thread_id": body.thread_id,
                "model_used": model_used,
                "latency_ms": round(timer.elapsed_ms, 2),
                "cache_hit": False,
                "keyword_heavy": bool(result.get("keyword_heavy")),
                "estimated_input": input_tokens,
                "estimated_output": output_tokens,
            }
        },
    )

    return ChatResponse(
        response=validated_response,
        thread_id=body.thread_id,
        model_used=model_used,
        cached=False,
        sources=result.get("sources") or [],
        chunks=result.get("chunks") or [],
        keyword_heavy=bool(result.get("keyword_heavy")),
        weights=result.get("weights") or [],
        processing_time_ms=round(timer.elapsed_ms, 2),
    )

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check for Docker/Kubernetes."""
    settings = get_settings()

    retrieval_ok = agent is not None and (
        not settings.supabase_database_url or agent.corpus.ready
    )
    checks = {
        "agent": agent is not None,
        "security": security is not None,
        "cache": cache is not None,
        "retrieval": retrieval_ok,
    }

    all_healthy = all(checks.values())

    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        environment=settings.app_env,
        checks=checks,
        document_count=agent.corpus.document_count if agent is not None else 0,
    )


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Metrics for monitoring dashboards."""
    summary = metrics.summary
    return MetricsResponse(**summary)


@app.get("/cache/stats")
async def cache_stats():
    """Cache performance statistics."""
    return cache.stats


@app.get("/", include_in_schema=False)
async def demo_page():
    """Client page: drop files, ask a question, see the passages."""
    page = Path(__file__).resolve().parent.parent / "static" / "index.html"
    return FileResponse(page)


@app.get("/documents", response_model=DocumentListResponse)
async def documents():
    """Files already ingested into the corpus."""
    if agent is None:
        raise HTTPException(status_code=503, detail="The API is still starting.")
    return DocumentListResponse(documents=agent.corpus.list_documents())


@app.post("/ingest", response_model=IngestResponse)
@limiter.limit(get_settings().rate_limit)
async def ingest(
    request: Request,
    files: list[UploadFile] | None = File(default=None),
    url: str = Form(default=""),
):
    """Save a pdf, txt, md, or py file, or one web page, and embed it."""
    if agent is None or not agent.corpus.ready:
        raise HTTPException(status_code=503, detail="Supabase is not available.")

    results = []
    for upload in files or []:
        if not upload.filename:
            continue
        data = await upload.read()
        try:
            results.append(await asyncio.to_thread(agent.corpus.ingest_bytes, upload.filename, data))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RetrievalUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception:
            logger.exception("Ingest failed")
            raise HTTPException(
                status_code=500,
                detail="The file was read, but Supabase rejected the save. Nothing was stored.",
            )

    if url.strip():
        try:
            results.append(await asyncio.to_thread(agent.corpus.ingest_url, url.strip()))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RetrievalUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception:
            logger.exception("Ingest failed")
            raise HTTPException(
                status_code=500,
                detail="The page was read, but Supabase rejected the save. Nothing was stored.",
            )

    if not results:
        raise HTTPException(status_code=400, detail="Drop a file or paste a URL.")

    return IngestResponse(results=results)


@app.delete("/documents/{file_hash}")
@limiter.limit(get_settings().rate_limit)
async def delete_document(request: Request, file_hash: str):
    """Remove one ingested file and its vectors."""
    if agent is None or not agent.corpus.ready:
        raise HTTPException(status_code=503, detail="Supabase is not available.")
    try:
        await asyncio.to_thread(agent.corpus.delete, file_hash)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="That file is not in the corpus.")
    except RetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {"deleted": file_hash}


@app.get("/files/{stored_name}")
async def uploaded_file(stored_name: str):
    """Serve an ingested file so source links can be opened."""
    try:
        path = resolve_upload(stored_name)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid file name.")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path)
