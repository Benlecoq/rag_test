from pydantic import BaseModel, Field
from datetime import datetime


class ChatRequest(BaseModel):
    """Incoming chat request."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The user's message to the agent"
    )

    thread_id: str = Field(
        default="default",
        description="Conversation thread ID"
    )

    use_multi_query: bool = False
    use_compression: bool = False

from pydantic import BaseModel, Field
from datetime import datetime, timezone


class ChatResponse(BaseModel):
    """Chat response returned to the client."""

    response: str
    thread_id: str
    model_used: str
    cached: bool = False
    sources: list[str] = Field(default_factory=list)
    chunks: list[dict] = Field(default_factory=list)
    keyword_heavy: bool = False
    weights: list[float] = Field(default_factory=list)
    processing_time_ms: float
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    environment: str
    version: str = "1.0.0"
    checks: dict = {}
    document_count: int = 0

class MetricsResponse(BaseModel):
    """Metrics endpoint response."""

    total_requests: int
    total_errors: int
    error_rate: str
    avg_latency_ms: float
    cache_hit_rate: str
    total_input_tokens: int
    total_output_tokens: int

class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: str | None = None
    request_id: str | None = None


class IngestedFile(BaseModel):
    """One file the corpus already knows about."""

    file_hash: str
    filename: str
    source: str
    status: str
    parent_count: int = 0
    child_count: int = 0


class IngestResponse(BaseModel):
    """Result of a file or URL ingest."""

    results: list[IngestedFile]


class DocumentListResponse(BaseModel):
    """Files currently in the corpus."""

    documents: list[IngestedFile]
