from functools import lru_cache

from pydantic_settings import BaseSettings

class Settings(BaseSettings):

    # LLM Configuration
    openai_api_key: str
    primary_model: str = "gpt-4o-mini"
    fallback_model: str = "gpt-4o-mini"

    # Langsmith
    langchain_tracing_v2: bool = True
    langchain_api_key: str = ""
    langchain_project: str = "production-api"

    # Application
    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = 300
    max_retries: int = 3
    retry_base_seconds: float = 0.4
    circuit_failure_limit: int = 5
    circuit_reset_seconds: float = 30
    # Empty keeps the local demo open. Set this before exposing the API.
    api_key: str = ""
    default_tenant: str = "local"

    # Supabase RAG. Empty URL keeps the original chat path working.
    supabase_database_url: str = ""
    vector_collection: str = "client_rag"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    embedding_cache_dir: str = "./embedding_cache"
    k: int = 3
    # Hybrid search fetches this many passages, then rerank keeps k.
    candidate_k: int = 12
    evidence_min_score: float = 0.22
    rerank_enabled: bool = True
    corrective_retrieval: bool = True
    # retrieve → grade → rewrite → retrieve, then answer or abstain.
    agentic_rag: bool = True
    retrieval_retries: int = 2
    relevance_min_score: float = 0.5
    semantic_chunking: bool = True
    # Title line on each embedded passage. Native late chunking needs Jina's
    # token vectors; those are not used. This is the stand-in the lesson shows
    # for a model that returns one vector per text.
    late_chunking: bool = True
    # LLM situates each passage at ingest. The prefix is stored, embedded, and shown
    # to the answer model. One model call per passage, only while indexing.
    contextual_retrieval: bool = True
    # Extra halfvec HNSW index. Queries keep using the float index until you benchmark.
    vector_quantization: bool = False
    max_question_tokens: int = 500
    max_input_tokens: int = 4000
    max_output_tokens: int = 500
    # Production balance from the notes: small index (M=16), more search effort
    # than the pgvector default of 40. ef_construction stays at the pgvector
    # default so ingest does not get slower.
    hnsw_m: int = 16
    hnsw_ef_construction: int = 64
    hnsw_ef_search: int = 100

    model_config = {"env_file": ".env", "extra": "ignore"}

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance - loaded once, reused everywhere."""
    return Settings()
