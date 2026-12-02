"""Rerank, evidence checks, chunking helpers, and tenant visibility.

These are pure functions. The corpus calls them. Tests call them without Supabase.
"""

import re
from collections import OrderedDict


def _tokens(text: str) -> int:
    from app.retrieval import estimate_tokens

    return estimate_tokens(text)


_CODE = re.compile(r"\b[A-Z]{1,6}-?\d{2,}\b|\d")
_QUESTION = re.compile(
    r"\b(how|what|why|when|where|who|which|explain|describe)\b",
    re.IGNORECASE,
)
_AGGREGATE = re.compile(
    r"oldest|earliest|latest|newest|how many|how much|which month|what month|busiest|"
    r"\b(most|least|total|average|count|every|all)\b|"
    r"when did .{0,40}start",
    re.IGNORECASE,
)
_DATE = re.compile(
    r"\b(?:(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])|"
    r"(?:0?[1-9]|[12]\d|3[01])[-/.](?:0?[1-9]|1[0-2])[-/.](?:19|20)\d{2}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+"
    r"(?:0?[1-9]|[12]\d|3[01]),?\s+(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[a-z0-9]+")


def cosine(left: list[float], right: list[float]) -> float:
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


def ensemble_weights(question: str) -> tuple[bool, list[float]]:
    """Guide weights. The retriever list is [bm25, semantic]."""
    if _CODE.search(question or ""):
        return True, [0.7, 0.3]
    words = (question or "").split()
    if _QUESTION.search(question or "") or len(words) >= 8:
        return False, [0.3, 0.7]
    return False, [0.5, 0.5]


def needs_full_coverage(question: str) -> bool:
    """Counts, earliest and latest dates, and totals need every document, not a sample."""
    return _AGGREGATE.search(question or "") is not None


def visible_to_tenant(metadata: dict | None, tenant: str, default_tenant: str) -> bool:
    """Documents ingested before tenants existed belong to the default tenant."""
    owner = str((metadata or {}).get("tenant_id") or default_tenant)
    return owner == tenant


def extract_dates(text: str) -> list[str]:
    found = []
    seen = set()
    for match in _DATE.findall(text or ""):
        if match not in seen:
            seen.add(match)
            found.append(match)
    return found


def lexical_overlap(question: str, text: str) -> float:
    query_terms = {word for word in _TOKEN.findall((question or "").lower()) if len(word) > 1}
    text_terms = {word for word in _TOKEN.findall((text or "").lower()) if len(word) > 1}
    if not query_terms:
        return 0.0
    return len(query_terms & text_terms) / len(query_terms)


def dedupe_documents(docs: list) -> list:
    seen = set()
    kept = []
    for doc in docs:
        key = re.sub(r"\s+", " ", (doc.page_content or "").strip().lower())[:400]
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(doc)
    return kept


def rerank_documents(question: str, docs: list, vectors: list[list[float]], query_vector: list[float]) -> list[tuple]:
    """Blend embedding similarity with word overlap, then sort high to low."""
    ranked = []
    for index, doc in enumerate(docs):
        overlap = lexical_overlap(question, doc.page_content)
        if query_vector and index < len(vectors) and vectors[index]:
            score = (0.75 * cosine(query_vector, vectors[index])) + (0.25 * overlap)
        else:
            score = overlap
        ranked.append((doc, score))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


def evidence_is_sufficient(score: float, threshold: float) -> bool:
    return score >= threshold


def parse_relevance(text: str) -> float:
    """A grader reply is a single 0–1 score. Unparsed replies count as uncertain."""
    try:
        score = float(str(text or "").strip().split()[0])
    except (TypeError, ValueError):
        return 0.5
    return min(1.0, max(0.0, score))


def route_retrieval(relevance_score: float, document_count: int, attempt: int, max_attempts: int, min_score: float = 0.5) -> str:
    """Course router: generate, rewrite the query, or stop."""
    if relevance_score >= min_score and document_count > 0:
        return "generate"
    if attempt < max_attempts:
        return "rewrite"
    if document_count > 0:
        return "generate"
    return "fallback"


def rewrite_query(question: str, complete) -> str:
    """One alternative query. Empty means the caller should not search again."""
    text = complete(
        "Rewrite the question as one short search query using words that would appear "
        "in the source documents. Reply with the query only.\n\n"
        + question
    )
    line = str(text or "").strip().splitlines()[0].strip().strip("\"'") if str(text or "").strip() else ""
    if not line or line.lower() == (question or "").strip().lower():
        return ""
    return line[:300]


def semantic_groups(text: str, embed_documents, max_tokens: int = 800) -> list[str] | None:
    """Split where neighboring sentences stop meaning the same thing.

    Returns None when the text is too short for a topic split, so the caller
    can use the recursive splitter instead.
    """
    parts = [part.strip() for part in _SENTENCE.split((text or "").strip()) if part.strip()]
    if len(parts) < 4:
        return None
    vectors = embed_documents(parts)
    if not vectors or len(vectors) != len(parts):
        return None
    distances = [1 - cosine(vectors[index], vectors[index + 1]) for index in range(len(parts) - 1)]
    if not distances:
        return None
    ordered = sorted(distances)
    cutoff = ordered[max(0, int(len(ordered) * 0.9) - 1)]
    groups = []
    current = [parts[0]]
    for index, part in enumerate(parts[1:], start=1):
        proposed = " ".join(current + [part])
        gap = distances[index - 1] >= cutoff and _tokens(" ".join(current)) > 40
        too_long = _tokens(proposed) > max_tokens
        if gap or too_long:
            groups.append(" ".join(current))
            current = [part]
        else:
            current.append(part)
    if current:
        groups.append(" ".join(current))
    return [group for group in groups if group.strip()]


def contextual_prefix(chunk: str, full_document: str, document_title: str, complete) -> str:
    """One or two sentences that situate a chunk. Empty if the model call fails.

    `complete` takes the prompt and returns the model text. The wording matches
    the course contextual-retrieval prompt.
    """
    bounded = (full_document or "")[:12000]
    prompt = (
        "You are an expert at adding context to document chunks.\n\n"
        "Given a document and a specific chunk from that document, write a SHORT\n"
        "context (1-2 sentences) that helps situate the chunk within the document.\n\n"
        "The context should include:\n"
        "- The document title/source if relevant\n"
        "- Key entities mentioned earlier in the document\n"
        "- Any important context that helps understand this chunk\n\n"
        "Keep it brief - just enough to disambiguate the chunk.\n"
        "Output ONLY the contextual prefix, nothing else.\n\n"
        f"Document Title: {document_title}\n\n"
        f"Full Document:\n{bounded}\n\n"
        f"Chunk to contextualize:\n{chunk}\n\n"
        "Write a brief contextual prefix for this chunk:"
    )
    try:
        raw = complete(prompt)
    except Exception:
        from app.monitoring import get_logger

        get_logger().exception("Contextual prefix failed; storing the raw passage")
        return ""
    text = " ".join(str(raw or "").strip().split())
    return text[:500]


def apply_context(chunk: str, prefix: str) -> str:
    """Course combination: the prefix, a space, then the original chunk."""
    prefix = (prefix or "").strip()
    if not prefix:
        return chunk
    return f"{prefix} {chunk}"


def embedding_text(
    filename: str,
    parent_text: str,
    chunk: str,
    prefix: str = "",
    include_header: bool = True,
) -> str:
    """Chunk text with the strategies current embeddings can apply.

    Overlap is handled by the splitter. This adds the rest: a title line, then
    the situating prefix. Native late chunking needs token vectors (Jina) and
    is not done here. With one vector per text, the lesson's stand-in is to
    embed the chunk with that document context already in the string.
    """
    body = apply_context(chunk, prefix)
    if not (prefix or "").strip():
        heading = ""
        for line in (parent_text or "").splitlines():
            if line.strip():
                heading = line.strip()[:200]
                break
        if heading and heading not in body:
            body = f"{heading} {body}"
    title = (filename or "").strip()
    header = f"[From: {title}]" if include_header and title else ""
    if header and header not in body:
        return f"{header} {body}"
    return body


def document_name(metadata: dict | None) -> str:
    metadata = metadata or {}
    name = str(metadata.get("filename") or metadata.get("source") or "")
    return name.split("#", 1)[0]


def coverage_documents(parents: list, tenant: str, default_tenant: str, max_tokens: int):
    """One passage per file, with every date that passage contains.

    Aggregate questions are answered from this list. If even the date lines
    do not fit the token budget, return nothing so the agent abstains.
    """
    from langchain_core.documents import Document

    grouped: OrderedDict = OrderedDict()
    for doc in parents:
        if not visible_to_tenant(doc.metadata, tenant, default_tenant):
            continue
        key = str((doc.metadata or {}).get("file_hash") or (doc.metadata or {}).get("source") or id(doc))
        grouped.setdefault(key, []).append(doc)
    if not grouped:
        return []

    built = []
    for group in grouped.values():
        text = "\n".join(doc.page_content for doc in group)
        dates = extract_dates(text)
        metadata = dict(group[0].metadata or {})
        name = metadata.get("filename") or document_name(metadata) or "document"
        source = metadata.get("source") or name
        date_line = "Dates found: " + (", ".join(dates) if dates else "none")
        excerpt = text.strip()[:600]
        built.append(Document(
            page_content=f"{name}\n{date_line}\n{excerpt}",
            metadata={**metadata, "source": source, "filename": name, "coverage": True},
        ))

    def cost(items) -> int:
        return _tokens("\n\n".join(item.page_content for item in items))

    reserve = max(200, max_tokens - 500)
    if cost(built) <= reserve:
        return built
    slim = []
    for item in built:
        lines = item.page_content.splitlines()
        slim.append(Document(
            page_content="\n".join(lines[:2]),
            metadata=item.metadata,
        ))
    if cost(slim) <= reserve:
        return slim
    return []


def pdf_needs_layout(docs: list) -> bool:
    """PyMuPDF text that is mostly tiny lines is usually a table."""
    text = "\n".join((doc.page_content or "") for doc in docs)
    if len(text.strip()) < 40:
        return True
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return True
    short = sum(1 for line in lines if len(line.strip()) <= 12)
    return (short / len(lines)) > 0.45


def rls_statements(default_tenant: str) -> list[str]:
    """Enable RLS without locking out the table owner.

    The app connects as the table owner, and that role bypasses RLS unless
    FORCE is set. Tenant filtering in search is what this process enforces.
    The policy covers a non-owner role that sets app.tenant_id for the session.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", default_tenant or ""):
        raise ValueError("Invalid tenant id")
    policy = f"""
        DO $$
        BEGIN
          IF NOT EXISTS (
            SELECT 1 FROM pg_policies
            WHERE schemaname = 'public'
              AND tablename = 'langchain_pg_embedding'
              AND policyname = 'tenant_isolation'
          ) THEN
            CREATE POLICY tenant_isolation ON langchain_pg_embedding
            USING (
              current_setting('app.tenant_id', true) IS NULL
              OR current_setting('app.tenant_id', true) = ''
              OR COALESCE(cmetadata->>'tenant_id', '{default_tenant}') = current_setting('app.tenant_id', true)
            );
          END IF;
        END $$;
    """
    return [
        "ALTER TABLE langchain_pg_embedding ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE langchain_pg_collection ENABLE ROW LEVEL SECURITY",
        policy,
    ]


class RetrievalCache:
    """LRU of hybrid-search results. The key includes the corpus version."""

    def __init__(self, max_entries: int = 128):
        self.max_entries = max_entries
        self._items: OrderedDict = OrderedDict()

    def get(self, key: str):
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def set(self, key: str, value) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()
