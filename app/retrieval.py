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

_parent_splitter = None
_child_splitter = None


def estimate_tokens(text: str) -> int:
    # Approximation from the course script, not a hard tokenizer guarantee.
    return len(text.split()) * 4 // 3


def ensemble_weights(question: str) -> tuple[bool, list[float]]:
    """Digit-heavy questions favor BM25. The retriever list is [bm25, semantic]."""
    keyword_heavy = any(char.isdigit() for char in question)
    weights = [0.7, 0.3] if keyword_heavy else [0.4, 0.6]
    return keyword_heavy, weights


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
            encoding_name="cl100k_base", chunk_size=800, chunk_overlap=100
        )
        _child_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base", chunk_size=200, chunk_overlap=20
        )
    return _parent_splitter, _child_splitter


def make_parents(docs):
    from langchain_text_splitters import Language, MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

    from app.monitoring import get_logger

    parent_splitter, _ = _splitters()
    parents = []
    for doc in docs:
        source = doc.metadata.get("source", "")
        try:
            if source.endswith(".md"):
                sections = MarkdownHeaderTextSplitter(
                    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
                ).split_text(doc.page_content)
                for section in sections:
                    section.metadata = {**doc.metadata, **section.metadata}
                parents.extend(parent_splitter.split_documents(sections))
            elif source.endswith(".py"):
                splitter = RecursiveCharacterTextSplitter.from_language(
                    language=Language.PYTHON, chunk_size=800, chunk_overlap=100
                )
                parents.extend(parent_splitter.split_documents(splitter.split_documents([doc])))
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

            raw = OpenAIEmbeddings(model=settings.embedding_model)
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
                self._prepare_hnsw(event, text)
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

    def _prepare_hnsw(self, event, text) -> None:
        settings = get_settings()
        m = int(settings.hnsw_m)
        ef_construction = int(settings.hnsw_ef_construction)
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
        with engine.begin() as conn:
            conn.execute(text(
                f"""
                CREATE INDEX IF NOT EXISTS langchain_pg_embedding_hnsw_idx
                ON langchain_pg_embedding
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = {m}, ef_construction = {ef_construction})
                """
            ))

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
            self.bm25.k = settings.k
        else:
            self.bm25 = None

    def list_documents(self) -> list[dict]:
        listed = []
        for entry in self.manifest:
            listed.append({
                "file_hash": entry["file_hash"],
                "filename": entry["filename"],
                "source": entry["source"],
                "status": "ready",
                "parent_count": entry.get("parent_count", 0),
                "child_count": entry.get("child_count", 0),
            })
        return listed

    @property
    def document_count(self) -> int:
        return len(self.manifest)

    def search(self, question: str, llm, use_multi_query: bool, use_compression: bool):
        from langchain_classic.retrievers import (
            ContextualCompressionRetriever,
            EnsembleRetriever,
            ParentDocumentRetriever,
        )
        from langchain_classic.retrievers.document_compressors import LLMChainExtractor
        from langchain_classic.retrievers.multi_query import MultiQueryRetriever

        keyword_heavy, weights = ensemble_weights(question)
        if not self.ready or self.bm25 is None or self.vectorstore is None:
            return [], keyword_heavy, weights

        settings = get_settings()
        _, child_splitter = _splitters()
        semantic = ParentDocumentRetriever(
            vectorstore=self.vectorstore,
            docstore=self.store,
            child_splitter=child_splitter,
            search_kwargs={"k": settings.k},
        )
        retriever = EnsembleRetriever(retrievers=[self.bm25, semantic], weights=weights)
        if use_multi_query:
            retriever = MultiQueryRetriever.from_llm(
                retriever=retriever, llm=llm, include_original=True
            )
        if use_compression:
            retriever = ContextualCompressionRetriever(
                base_retriever=retriever,
                base_compressor=LLMChainExtractor.from_llm(llm),
            )
        docs = retriever.invoke(question)[: settings.k]
        return docs, keyword_heavy, weights

    def ingest_bytes(self, filename: str, data: bytes) -> dict:
        problem = validate_upload(filename, len(data))
        if problem:
            raise ValueError(problem)
        if not self.ready:
            raise RetrievalUnavailable(self.error or "Supabase is not available.")

        digest = hashlib.sha256(data).hexdigest()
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
            )
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def ingest_url(self, url: str) -> dict:
        if not self.ready:
            raise RetrievalUnavailable(self.error or "Supabase is not available.")
        clean_url = public_http_url(url)
        from langchain_community.document_loaders import WebBaseLoader

        docs = WebBaseLoader(clean_url).load()
        text = "\n\n".join(doc.page_content for doc in docs).strip()
        if not text:
            raise ValueError("That page had no text to ingest.")
        data = text.encode("utf-8")
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("That page is larger than 10 MB of text.")
        digest = hashlib.sha256(data).hexdigest()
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

    def _load_file(self, path: Path, filename: str, stored_name: str):
        from langchain_community.document_loaders import PyPDFLoader, TextLoader

        extension = path.suffix.lower()
        if extension == ".pdf":
            docs = PyPDFLoader(str(path)).load()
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

    def _index_documents(self, docs, digest, filename, source, stored_name, upload_path: Path) -> dict:
        for doc in docs:
            doc.page_content = _strip_nul(doc.page_content)
            doc.metadata = _json_meta(doc.metadata)
        _, child_splitter = _splitters()
        parents = make_parents(docs)
        if not parents:
            upload_path.unlink(missing_ok=True)
            raise ValueError("No text found in that file.")

        children = []
        child_ids = []
        parent_records = []
        for index, parent in enumerate(parents):
            parent_id = f"{digest}_parent_{index}"
            parent.metadata["file_hash"] = digest
            parent.metadata.setdefault("source", source)
            parent.metadata.setdefault("filename", filename)
            parent_records.append({
                "id": parent_id,
                "page_content": parent.page_content,
                "metadata": _json_meta(parent.metadata),
            })
            for child_index, child in enumerate(child_splitter.split_documents([parent])):
                child.metadata["doc_id"] = parent_id
                child.metadata["file_hash"] = digest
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
