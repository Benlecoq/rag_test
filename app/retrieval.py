"""Ingest, chunking, and Supabase hybrid search.

The LangGraph agent calls this. It does not own the corpus.
Parents live on disk so a restart does not re-embed.
"""

import hashlib
import ipaddress
import json
import re
from pathlib import Path
from urllib.parse import urlparse

from app.config import get_settings


class RetrievalUnavailable(Exception):
    """Supabase is configured, but the vector store could not be opened."""


UPLOADS_DIR = Path("uploads")
DATA_DIR = Path("data")
MANIFEST_PATH = DATA_DIR / "manifest.json"
PARENTS_DIR = DATA_DIR / "parents"
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".py"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# 15% overlap sits in the course's 10–20% band. Parents are what the model reads.
# Children are what the vector index searches.
PARENT_CHUNK_TOKENS = 800
PARENT_OVERLAP_TOKENS = 120
CHILD_CHUNK_TOKENS = 200
CHILD_OVERLAP_TOKENS = 30

_parent_splitter = None
_child_splitter = None


def estimate_tokens(text: str) -> int:
    # Approximation from the course script, not a hard tokenizer guarantee.
    return len(text.split()) * 4 // 3


def ensemble_weights(question: str) -> tuple[bool, list[float]]:
    """Codes favor BM25. Natural language favors vectors. Mixed stays even."""
    from app.quality import ensemble_weights as guide_weights

    return guide_weights(question)


def content_digest(data: bytes, tenant: str, default_tenant: str) -> str:
    """Same bytes stay one document for the default tenant.

    Other tenants get their own id so a shared file does not cross the filter.
    """
    raw = hashlib.sha256(data).hexdigest()
    if tenant == default_tenant:
        return raw
    return hashlib.sha256(f"{tenant}\0{raw}".encode()).hexdigest()


def validate_upload(filename: str, size: int) -> str | None:
    extension = Path(filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        return "Unsupported file type. Use pdf, txt, md, or py."
    if size > MAX_UPLOAD_BYTES:
        return "File is larger than 10 MB."
    return None


def safe_filename(name: str) -> str:
    base = Path(name or "upload").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return (cleaned or "upload")[:80]


def resolve_upload(stored_name: str) -> Path:
    if not stored_name or stored_name != Path(stored_name).name or ".." in stored_name:
        raise ValueError("Invalid file name")
    root = UPLOADS_DIR.resolve()
    path = (root / stored_name).resolve()
    if path.parent != root:
        raise ValueError("Invalid file name")
    if not path.is_file():
        raise FileNotFoundError(stored_name)
    return path


def find_manifest_entry(files: list[dict], file_hash: str) -> dict | None:
    for entry in files:
        if entry.get("file_hash") == file_hash:
            return entry
    return None


def public_http_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or not host:
        raise ValueError("URL must start with http:// or https://")
    if host in {"localhost", "0.0.0.0"} or host.endswith(".local"):
        raise ValueError("That URL is not allowed.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address and (address.is_private or address.is_loopback or address.is_link_local or address.is_reserved):
        raise ValueError("That URL is not allowed.")
    return url.strip()


def _splitters():
    global _parent_splitter, _child_splitter
    if _parent_splitter is None:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        _parent_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=PARENT_CHUNK_TOKENS,
            chunk_overlap=PARENT_OVERLAP_TOKENS,
        )
        _child_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=CHILD_CHUNK_TOKENS,
            chunk_overlap=CHILD_OVERLAP_TOKENS,
        )
    return _parent_splitter, _child_splitter


def make_parents(docs, embed_documents=None):
    from langchain_core.documents import Document
    from langchain_text_splitters import Language, MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

    from app.monitoring import get_logger
    from app.quality import document_name, semantic_groups

    parent_splitter, _ = _splitters()
    parents = []
    for doc in docs:
        name = document_name(doc.metadata)
        try:
            if name.endswith(".md"):
                sections = MarkdownHeaderTextSplitter(
                    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
                ).split_text(doc.page_content)
                for section in sections:
                    section.metadata = {**doc.metadata, **section.metadata}
                parents.extend(parent_splitter.split_documents(sections))
            elif name.endswith(".py"):
                splitter = RecursiveCharacterTextSplitter.from_language(
                    language=Language.PYTHON,
                    chunk_size=PARENT_CHUNK_TOKENS,
                    chunk_overlap=PARENT_OVERLAP_TOKENS,
                )
                parents.extend(parent_splitter.split_documents(splitter.split_documents([doc])))
            elif name.endswith(".txt") and embed_documents is not None:
                groups = semantic_groups(doc.page_content, embed_documents)
                if not groups:
                    parents.extend(parent_splitter.split_documents([doc]))
                else:
                    for group in groups:
                        parents.append(Document(page_content=group, metadata=dict(doc.metadata)))
            else:
                parents.extend(parent_splitter.split_documents([doc]))
        except Exception:
            get_logger().exception("Content-specific splitting failed; using recursive fallback")
            parents.extend(parent_splitter.split_documents([doc]))
    return [doc for doc in parents if doc.page_content.strip()]


def _strip_nul(value: str) -> str:
    """Postgres text columns reject NUL bytes that some PDFs contain."""
    return value.replace("\x00", "")


def _json_meta(metadata: dict) -> dict:
    clean = {}
    for key, value in metadata.items():
        if isinstance(value, str):
            clean[key] = _strip_nul(value)
        elif isinstance(value, (int, float, bool)) or value is None:
            clean[key] = value
        else:
            clean[key] = _strip_nul(str(value))
    return clean


def _safe_db_error(exc: Exception) -> str:
    text = str(exc)
    url = get_settings().supabase_database_url
    if url:
        text = text.replace(url, "postgresql://***")
    return text[:500]


class Corpus:
    """Uploaded files, parent chunks on disk, child vectors in Supabase."""

    def __init__(self):
        self.ready = False
        self.error = ""
        self.vectorstore = None
        self.embeddings = None
        self.store = None
        self.bm25 = None
        self.parents: list = []
        self.manifest: list[dict] = []
        from app.quality import RetrievalCache

        self.retrieval_cache = RetrievalCache()
        self._context_llm = None
        self._load_manifest()
        self._reload_memory()
        self._connect()

    def _connect(self) -> None:
        settings = get_settings()
        if not settings.supabase_database_url:
            return
        try:
            from sqlalchemy import event, text
            from langchain_classic.embeddings.cache import CacheBackedEmbeddings
            from langchain_classic.storage import LocalFileStore
            from langchain_openai import OpenAIEmbeddings
            from langchain_postgres import PGVector

            embedding_kwargs = {"model": settings.embedding_model}
            # text-embedding-3 accepts a shorter vector. 1536 stays the default
            # so an existing collection does not need to be re-embedded.
            if "text-embedding-3" in settings.embedding_model and settings.embedding_dimensions:
                embedding_kwargs["dimensions"] = settings.embedding_dimensions
            raw = OpenAIEmbeddings(**embedding_kwargs)
            self.embeddings = CacheBackedEmbeddings.from_bytes_store(
                underlying_embeddings=raw,
                document_embedding_cache=LocalFileStore(settings.embedding_cache_dir),
                namespace=f"{settings.embedding_model}-{settings.embedding_dimensions}",
                query_embedding_cache=True,
            )
            connection = settings.supabase_database_url.replace(
                "postgresql://", "postgresql+psycopg://", 1
            )
            self.vectorstore = PGVector(
                connection=connection,
                embeddings=self.embeddings,
                collection_name=settings.vector_collection,
                use_jsonb=True,
                embedding_length=settings.embedding_dimensions,
                engine_args={"connect_args": {"connect_timeout": 5}},
            )
            try:
                self._listen_ef_search(event)
                self._ensure_indexes(text)
            except Exception as exc:
                from app.monitoring import get_logger

                get_logger().error(
                    "HNSW index was not created",
                    extra={"extra_data": {"error": _safe_db_error(exc)}},
                )
            self.ready = True
            self.error = ""
        except Exception as exc:
            self.ready = False
            self.vectorstore = None
            self.error = _safe_db_error(exc)
            from app.monitoring import get_logger

            get_logger().error(
                "Supabase retrieval is unavailable",
                extra={"extra_data": {"error": self.error}},
            )

    def _listen_ef_search(self, event) -> None:
        settings = get_settings()
        ef_search = int(settings.hnsw_ef_search)
        engine = self.vectorstore._engine

        def _on_connect(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute(f"SET hnsw.ef_search = {ef_search}")
            except Exception:
                dbapi_connection.rollback()
            finally:
                cursor.close()

        event.listen(engine, "connect", _on_connect)
        engine.dispose()

    def _ensure_indexes(self, text=None) -> None:
        """Give the embedding column a fixed size, then build HNSW.

        pgvector refuses an HNSW index on an unsized vector column. Optional
        halfvec is a second index; queries still use the float index.
        """
        from sqlalchemy import text as sql_text

        from app.monitoring import get_logger
        from app.quality import rls_statements

        if text is None:
            text = sql_text
        settings = get_settings()
        dims = int(settings.embedding_dimensions)
        m = int(settings.hnsw_m)
        ef_construction = int(settings.hnsw_ef_construction)
        engine = self.vectorstore._engine
        logger = get_logger()
        with engine.begin() as conn:
            row = conn.execute(text(
                """
                SELECT pg_catalog.format_type(a.atttypid, a.atttypmod) AS formatted
                FROM pg_catalog.pg_attribute a
                JOIN pg_catalog.pg_class c ON c.oid = a.attrelid
                JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public'
                  AND c.relname = 'langchain_pg_embedding'
                  AND a.attname = 'embedding'
                  AND a.attnum > 0
                  AND NOT a.attisdropped
                LIMIT 1
                """
            )).first()
            if row is None:
                logger.info("Vector table is not created yet; HNSW waits for the first ingest")
                return
            formatted = str(row[0])
            if formatted == "vector":
                conn.execute(text(
                    f"ALTER TABLE langchain_pg_embedding "
                    f"ALTER COLUMN embedding TYPE vector({dims}) "
                    f"USING embedding::vector({dims})"
                ))
            conn.execute(text(
                f"""
                CREATE INDEX IF NOT EXISTS langchain_pg_embedding_hnsw_idx
                ON langchain_pg_embedding
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = {m}, ef_construction = {ef_construction})
                """
            ))
        if settings.vector_quantization:
            try:
                with engine.begin() as conn:
                    conn.execute(text(
                        f"""
                        CREATE INDEX IF NOT EXISTS langchain_pg_embedding_hnsw_half_idx
                        ON langchain_pg_embedding
                        USING hnsw ((embedding::halfvec({dims})) halfvec_cosine_ops)
                        WITH (m = {m}, ef_construction = {ef_construction})
                        """
                    ))
            except Exception as exc:
                logger.error(
                    "Halfvec index was not created",
                    extra={"extra_data": {"error": _safe_db_error(exc)}},
                )
        try:
            with engine.begin() as conn:
                for statement in rls_statements(settings.default_tenant):
                    conn.execute(text(statement))
        except Exception as exc:
            logger.error(
                "Row level security was not applied",
                extra={"extra_data": {"error": _safe_db_error(exc)}},
            )

    def embed_query(self, text: str) -> list[float]:
        if self.embeddings is None:
            raise RetrievalUnavailable(self.error or "Supabase is not available.")
        return self.embeddings.embed_query(text)

    def _load_manifest(self) -> None:
        if not MANIFEST_PATH.is_file():
            self.manifest = []
            return
        try:
            payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            self.manifest = list(payload.get("files", []))
        except (OSError, json.JSONDecodeError):
            self.manifest = []

    def _save_manifest(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(
            json.dumps({"files": self.manifest}, indent=2),
            encoding="utf-8",
        )

    def _parent_path(self, file_hash: str) -> Path:
        return PARENTS_DIR / f"{file_hash}.json"

    def _read_parents(self, file_hash: str) -> list[dict]:
        path = self._parent_path(file_hash)
        if not path.is_file():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return list(payload.get("parents", []))

    def _reload_memory(self) -> None:
        from langchain_classic.storage import InMemoryStore
        from langchain_community.retrievers import BM25Retriever
        from langchain_core.documents import Document

        self.store = InMemoryStore()
        self.parents = []
        items = []
        for entry in self.manifest:
            for parent in self._read_parents(entry["file_hash"]):
                doc = Document(
                    page_content=parent.get("page_content", ""),
                    metadata=parent.get("metadata") or {},
                )
                if not doc.page_content.strip():
                    continue
                self.parents.append(doc)
                items.append((parent["id"], doc))
        if items:
            self.store.mset(items)
        if self.parents:
            settings = get_settings()
            self.bm25 = BM25Retriever.from_documents(self.parents)
            self.bm25.k = settings.candidate_k
        else:
            self.bm25 = None
        self.retrieval_cache.clear()

    def version(self, tenant: str) -> str:
        from app.quality import visible_to_tenant

        settings = get_settings()
        hashes = [
            entry["file_hash"]
            for entry in self.manifest
            if visible_to_tenant(entry, tenant, settings.default_tenant)
        ]
        return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()[:16]

    def list_documents(self, tenant: str | None = None) -> list[dict]:
        from app.quality import visible_to_tenant

        settings = get_settings()
        listed = []
        for entry in self.manifest:
            if tenant is not None and not visible_to_tenant(entry, tenant, settings.default_tenant):
                continue
            listed.append({
                "file_hash": entry["file_hash"],
                "filename": entry["filename"],
                "source": entry["source"],
                "status": "ready",
                "parent_count": entry.get("parent_count", 0),
                "child_count": entry.get("child_count", 0),
            })
        return listed

    def entry_for_stored_name(self, stored_name: str) -> dict | None:
        for entry in self.manifest:
            if entry.get("stored_name") == stored_name:
                return entry
        return None

    @property
    def document_count(self) -> int:
        return len(self.manifest)

    def search(
        self,
        question: str,
        llm,
        use_multi_query: bool,
        use_compression: bool,
        tenant: str | None = None,
        allow_rewrite: bool | None = None,
    ):
        from app.quality import (
            coverage_documents,
            dedupe_documents,
            evidence_is_sufficient,
            needs_full_coverage,
            rewrite_query,
            visible_to_tenant,
        )

        settings = get_settings()
        tenant = tenant or settings.default_tenant
        rewrite_ok = settings.corrective_retrieval if allow_rewrite is None else allow_rewrite
        keyword_heavy, weights = ensemble_weights(question)
        if not self.ready or self.vectorstore is None:
            return [], keyword_heavy, weights

        cache_key = "|".join([
            tenant,
            self.version(tenant),
            question.strip().lower(),
            "1" if use_multi_query else "0",
            "1" if use_compression else "0",
            "1" if rewrite_ok else "0",
            settings.embedding_model,
            str(settings.embedding_dimensions),
        ])
        cached = self.retrieval_cache.get(cache_key)
        if cached is not None:
            return cached

        if needs_full_coverage(question):
            docs = coverage_documents(
                self.parents,
                tenant,
                settings.default_tenant,
                settings.max_input_tokens,
            )
            result = (docs, keyword_heavy, weights)
            self.retrieval_cache.set(cache_key, result)
            return result

        docs = self._hybrid_docs(question, llm, use_multi_query, tenant)
        docs = [
            doc for doc in dedupe_documents(docs)
            if visible_to_tenant(doc.metadata, tenant, settings.default_tenant)
        ]
        ranked = self._rank(question, docs)
        score = ranked[0][1] if ranked else 0.0
        if (
            not evidence_is_sufficient(score, settings.evidence_min_score)
            and rewrite_ok
            and llm is not None
        ):
            try:
                rewritten = rewrite_query(question, lambda prompt: llm.invoke(prompt).content)
            except Exception:
                rewritten = ""
            if rewritten:
                second = self._hybrid_docs(rewritten, llm, False, tenant)
                second = [
                    doc for doc in dedupe_documents(second)
                    if visible_to_tenant(doc.metadata, tenant, settings.default_tenant)
                ]
                ranked = self._rank(rewritten, second)
                score = ranked[0][1] if ranked else 0.0
        if not ranked or not evidence_is_sufficient(score, settings.evidence_min_score):
            result = ([], keyword_heavy, weights)
            self.retrieval_cache.set(cache_key, result)
            return result

        top = [doc for doc, _score in ranked[: settings.k]]
        if use_compression and llm is not None and top:
            top = self._compress(llm, question, top) or top
        result = (top, keyword_heavy, weights)
        self.retrieval_cache.set(cache_key, result)
        return result

    def _parents_for(self, tenant: str) -> list:
        from app.quality import visible_to_tenant

        settings = get_settings()
        return [
            doc for doc in self.parents
            if visible_to_tenant(doc.metadata, tenant, settings.default_tenant)
        ]

    def _hybrid_docs(self, question: str, llm, use_multi_query: bool, tenant: str) -> list:
        from langchain_classic.retrievers import EnsembleRetriever, ParentDocumentRetriever
        from langchain_classic.retrievers.multi_query import MultiQueryRetriever
        from langchain_community.retrievers import BM25Retriever

        from app.monitoring import get_logger
        from app.quality import visible_to_tenant

        settings = get_settings()
        parents = self._parents_for(tenant)
        if not parents or self.vectorstore is None:
            return []
        bm25 = BM25Retriever.from_documents(parents)
        bm25.k = settings.candidate_k
        _, child_splitter = _splitters()
        vector_k = settings.candidate_k
        if tenant == settings.default_tenant and any(
            not visible_to_tenant(entry, tenant, settings.default_tenant)
            for entry in self.manifest
        ):
            vector_k = settings.candidate_k * 4
        search_kwargs = {"k": vector_k}
        if tenant != settings.default_tenant:
            search_kwargs["filter"] = {"tenant_id": tenant}
        semantic = ParentDocumentRetriever(
            vectorstore=self.vectorstore,
            docstore=self.store,
            child_splitter=child_splitter,
            search_kwargs=search_kwargs,
        )
        _keyword_heavy, weights = ensemble_weights(question)
        retriever = EnsembleRetriever(retrievers=[bm25, semantic], weights=weights)
        if use_multi_query and llm is not None:
            retriever = MultiQueryRetriever.from_llm(
                retriever=retriever, llm=llm, include_original=True
            )
        try:
            return list(retriever.invoke(question))
        except Exception:
            get_logger().exception("Hybrid search failed")
            return []

    def _rank(self, question: str, docs: list) -> list:
        from app.quality import rerank_documents

        if not docs:
            return []
        if not get_settings().rerank_enabled:
            return [(doc, 1.0) for doc in docs]
        try:
            query_vector = self.embed_query(question)
            vectors = self.embeddings.embed_documents([doc.page_content[:8000] for doc in docs])
        except Exception:
            query_vector = []
            vectors = []
        return rerank_documents(question, docs, vectors, query_vector)

    def _compress(self, llm, question: str, docs: list) -> list:
        from langchain_classic.retrievers.document_compressors import LLMChainExtractor

        try:
            compressed = LLMChainExtractor.from_llm(llm).compress_documents(docs, question)
            return list(compressed)
        except Exception:
            return docs

    def ingest_bytes(self, filename: str, data: bytes, tenant: str | None = None) -> dict:
        problem = validate_upload(filename, len(data))
        if problem:
            raise ValueError(problem)
        if not self.ready:
            raise RetrievalUnavailable(self.error or "Supabase is not available.")

        settings = get_settings()
        tenant = tenant or settings.default_tenant
        digest = content_digest(data, tenant, settings.default_tenant)
        existing = find_manifest_entry(self.manifest, digest)
        if existing:
            return {**self._public_entry(existing), "status": "already_ingested"}

        stored_name = f"{digest[:12]}_{safe_filename(filename)}"
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        path = UPLOADS_DIR / stored_name
        path.write_bytes(data)
        try:
            docs = self._load_file(path, filename, stored_name)
            return self._index_documents(
                docs,
                digest=digest,
                filename=Path(filename).name,
                source=f"/files/{stored_name}",
                stored_name=stored_name,
                upload_path=path,
                tenant=tenant,
            )
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def ingest_url(self, url: str, tenant: str | None = None) -> dict:
        if not self.ready:
            raise RetrievalUnavailable(self.error or "Supabase is not available.")
        settings = get_settings()
        tenant = tenant or settings.default_tenant
        clean_url = public_http_url(url)
        from langchain_community.document_loaders import WebBaseLoader

        docs = WebBaseLoader(clean_url).load()
        text = "\n\n".join(doc.page_content for doc in docs).strip()
        if not text:
            raise ValueError("That page had no text to ingest.")
        data = text.encode("utf-8")
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("That page is larger than 10 MB of text.")
        digest = content_digest(data, tenant, settings.default_tenant)
        existing = find_manifest_entry(self.manifest, digest)
        if existing:
            return {**self._public_entry(existing), "status": "already_ingested"}

        filename = safe_filename(urlparse(clean_url).path or "page") 
        if not filename.endswith(".txt"):
            filename = f"{filename}.txt"
        stored_name = f"{digest[:12]}_{filename}"
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        path = UPLOADS_DIR / stored_name
        path.write_bytes(data)
        for doc in docs:
            doc.metadata["source"] = clean_url
            doc.metadata["filename"] = filename
            doc.metadata["file_hash"] = digest
        try:
            return self._index_documents(
                docs,
                digest=digest,
                filename=filename,
                source=clean_url,
                stored_name=stored_name,
                upload_path=path,
                tenant=tenant,
            )
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def delete(self, file_hash: str) -> None:
        entry = find_manifest_entry(self.manifest, file_hash)
        if entry is None:
            raise FileNotFoundError(file_hash)
        if self.vectorstore is not None and entry.get("child_ids"):
            self.vectorstore.delete(ids=entry["child_ids"], collection_only=True)
        stored_name = entry.get("stored_name")
        if stored_name:
            try:
                resolve_upload(stored_name).unlink(missing_ok=True)
            except (ValueError, FileNotFoundError):
                pass
        self._parent_path(file_hash).unlink(missing_ok=True)
        self.manifest = [item for item in self.manifest if item.get("file_hash") != file_hash]
        self._save_manifest()
        self._reload_memory()

    def _load_pdf(self, path: Path):
        from langchain_community.document_loaders import PyPDFLoader

        from app.monitoring import get_logger
        from app.quality import pdf_needs_layout

        logger = get_logger()
        docs = None
        try:
            from langchain_community.document_loaders import PyMuPDFLoader

            docs = PyMuPDFLoader(str(path)).load()
        except Exception:
            logger.exception("PyMuPDF could not read the PDF; trying PyPDF")
        if docs and pdf_needs_layout(docs):
            try:
                from langchain_community.document_loaders import UnstructuredPDFLoader

                laid_out = UnstructuredPDFLoader(str(path), mode="elements", strategy="fast").load()
                if laid_out:
                    return laid_out
            except Exception:
                logger.info("Unstructured PDF loader is unavailable; keeping PyMuPDF text")
        if docs:
            return docs
        return PyPDFLoader(str(path)).load()

    def _load_file(self, path: Path, filename: str, stored_name: str):
        from langchain_community.document_loaders import TextLoader

        extension = path.suffix.lower()
        if extension == ".pdf":
            docs = self._load_pdf(path)
        else:
            docs = TextLoader(str(path), encoding="utf-8").load()
        for doc in docs:
            page = doc.metadata.get("page")
            source = f"/files/{stored_name}"
            if page is not None:
                source += f"#page={int(page) + 1}"
            doc.metadata["source"] = source
            doc.metadata["filename"] = Path(filename).name
        return docs

    def _complete_context(self, prompt: str) -> str:
        from langchain_core.messages import HumanMessage
        from langchain_openai import ChatOpenAI

        settings = get_settings()
        if self._context_llm is None:
            self._context_llm = ChatOpenAI(
                model=settings.primary_model,
                temperature=0,
                timeout=30,
                max_retries=1,
                max_tokens=120,
            )
        response = self._context_llm.invoke([HumanMessage(content=prompt)])
        return response.content

    def _index_documents(self, docs, digest, filename, source, stored_name, upload_path: Path, tenant: str) -> dict:
        from langchain_core.documents import Document

        from app.monitoring import get_logger
        from app.quality import contextual_prefix, embedding_text

        settings = get_settings()
        for doc in docs:
            doc.page_content = _strip_nul(doc.page_content)
            doc.metadata = _json_meta(doc.metadata)
            doc.metadata["tenant_id"] = tenant
        full_document = "\n\n".join(doc.page_content for doc in docs)
        _, child_splitter = _splitters()
        embedder = None
        # Sentence embeddings are a second paid pass. Skip them when each passage
        # already gets one situating prefix.
        if (
            settings.semantic_chunking
            and not settings.contextual_retrieval
            and self.embeddings is not None
        ):
            embedder = self.embeddings.embed_documents
        parents = make_parents(docs, embed_documents=embedder)
        if not parents:
            upload_path.unlink(missing_ok=True)
            raise ValueError("No text found in that file.")

        children = []
        child_ids = []
        parent_records = []
        for index, parent in enumerate(parents):
            parent_id = f"{digest}_parent_{index}"
            original = parent.page_content
            prefix = ""
            if settings.contextual_retrieval:
                prefix = contextual_prefix(
                    original, full_document, filename, self._complete_context
                )
            if prefix or settings.late_chunking:
                if prefix:
                    parent.metadata["context_prefix"] = prefix
                    parent.metadata["original_chunk"] = original
                parent.page_content = embedding_text(
                    filename,
                    original,
                    original,
                    prefix,
                    include_header=settings.late_chunking,
                )
            parent.metadata["file_hash"] = digest
            parent.metadata["tenant_id"] = tenant
            parent.metadata.setdefault("source", source)
            parent.metadata.setdefault("filename", filename)
            parent_records.append({
                "id": parent_id,
                "page_content": parent.page_content,
                "metadata": _json_meta(parent.metadata),
            })
            raw_parent = Document(page_content=original, metadata=dict(parent.metadata))
            for child_index, child in enumerate(child_splitter.split_documents([raw_parent])):
                child.metadata["doc_id"] = parent_id
                child.metadata["file_hash"] = digest
                child.metadata["tenant_id"] = tenant
                raw_child = child.page_content
                if prefix or settings.late_chunking:
                    if prefix:
                        child.metadata["context_prefix"] = prefix
                        child.metadata["original_chunk"] = raw_child
                    child.page_content = embedding_text(
                        filename,
                        original,
                        raw_child,
                        prefix,
                        include_header=settings.late_chunking,
                    )
                children.append(child)
                child_ids.append(f"{parent_id}_child_{child_index}")

        PARENTS_DIR.mkdir(parents=True, exist_ok=True)
        parent_path = self._parent_path(digest)
        parent_path.write_text(
            json.dumps({"parents": parent_records}),
            encoding="utf-8",
        )
        try:
            self.vectorstore.create_tables_if_not_exists()
            self.vectorstore.create_collection()
            try:
                self._ensure_indexes()
            except Exception as exc:
                get_logger().error(
                    "HNSW index was not created",
                    extra={"extra_data": {"error": _safe_db_error(exc)}},
                )
            self.vectorstore.add_documents(children, ids=child_ids)
        except Exception:
            parent_path.unlink(missing_ok=True)
            raise

        entry = {
            "file_hash": digest,
            "filename": filename,
            "stored_name": stored_name,
            "source": source,
            "parent_count": len(parent_records),
            "child_count": len(child_ids),
            "parent_ids": [record["id"] for record in parent_records],
            "child_ids": child_ids,
            "tenant_id": tenant,
        }
        self.manifest.append(entry)
        self._save_manifest()
        self._reload_memory()
        return {**self._public_entry(entry), "status": "ingested"}

    def _public_entry(self, entry: dict) -> dict:
        return {
            "file_hash": entry["file_hash"],
            "filename": entry["filename"],
            "source": entry["source"],
            "parent_count": entry.get("parent_count", 0),
            "child_count": entry.get("child_count", 0),
        }
