import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Tune according to the client's corpus, latency requirements and budget.
K = 3
MAX_QUESTION_TOKENS = 500
MAX_INPUT_TOKENS = 4000
MAX_OUTPUT_TOKENS = 500
USE_MULTI_QUERY = False  # Extra LLM and retrieval calls
USE_COMPRESSION = False  # Extra LLM calls per retrieved document
USER_ID = "demo_user"
PDF_PATHS = []  # e.g. ["./docs/manual.pdf"]
WEB_URLS = []  # trappusted URLs only
TEXT_PATHS = []  # e.g. ["./docs/guide.md", "./docs/example.py"]

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-6-luna"
REASONING_EFFORT = "none"
TEMPERATURE = 0
TIMEOUT = 30
EMBEDDING_CACHE_DIR = "./embedding_cache"
EMBEDDING_NAMESPACE = "text-embedding-3-small-1536"


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _parse_rate_limit(value: str | None) -> int:
    """Parse the N/minute form into a call count per 60 seconds."""
    raw = "20/minute" if value is None or not value.strip() else value.strip()
    count, sep, unit = raw.partition("/")
    if not sep or unit.strip().lower() != "minute":
        return 20
    try:
        return int(count.strip())
    except ValueError:
        return 20


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
SUPABASE_DATABASE_URL = os.getenv("SUPABASE_DATABASE_URL", "")
APP_ENV = os.getenv("APP_ENV", "development")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"
RATE_LIMIT = _parse_rate_limit(os.getenv("RATE_LIMIT"))
CACHE_TTL_SECONDS = _int_env("CACHE_TTL_SECONDS", 300)
MAX_RETRIES = _int_env("MAX_RETRIES", 3)
