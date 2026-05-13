from __future__ import annotations

import hashlib
import shutil
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from ..config import settings
from ..database import SessionLocal
from ..exceptions import ExternalServiceError
from ..models import HRDocument
from ..utils.helpers import ensure_directories
from ..utils.logger import logger
from ..utils.retry import run_with_retry


VECTOR_STORE_MARKER = settings.log_dir / "active_vector_store.txt"
VECTOR_STORE_MODE = "persistent"


class RetryingOllamaEmbeddings(Embeddings):
    def __init__(self) -> None:
        self._client = OllamaEmbeddings(
            base_url=settings.ollama_base_url,
            model=settings.embedding_model,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return run_with_retry(
            lambda: self._client.embed_documents(texts),
            operation_name="ollama_embeddings.embed_documents",
        )

    def embed_query(self, text: str) -> list[float]:
        return run_with_retry(
            lambda: self._client.embed_query(text),
            operation_name="ollama_embeddings.embed_query",
        )


@lru_cache(maxsize=1)
def get_embeddings() -> RetryingOllamaEmbeddings:
    return RetryingOllamaEmbeddings()


def _embedded_document_count() -> int:
    with SessionLocal() as db:
        return (
            db.query(HRDocument)
            .filter(HRDocument.is_embedded.is_(True))
            .count()
        )


def _default_vector_store_path() -> Path:
    return Path(settings.vector_db_path)


def _recovery_vector_store_path() -> Path:
    return _default_vector_store_path().parent / f"{_default_vector_store_path().name}_recovered"


def _read_active_vector_store_path() -> Path:
    if VECTOR_STORE_MARKER.exists():
        raw_path = VECTOR_STORE_MARKER.read_text(encoding="utf-8").strip()
        if raw_path:
            return Path(raw_path)
    return _default_vector_store_path()


def _write_active_vector_store_path(path: Path) -> None:
    VECTOR_STORE_MARKER.parent.mkdir(parents=True, exist_ok=True)
    if path == _default_vector_store_path():
        VECTOR_STORE_MARKER.unlink(missing_ok=True)
        return
    VECTOR_STORE_MARKER.write_text(str(path), encoding="utf-8")


def _archive_vector_store(path: Path) -> Path | None:
    if not path.exists():
        return None

    backup_path = path.parent / f"{path.name}_corrupt_{datetime.utcnow():%Y%m%d%H%M%S}"
    backup_path.mkdir(parents=True, exist_ok=True)

    for item in path.iterdir():
        try:
            shutil.move(str(item), str(backup_path / item.name))
        except PermissionError:
            logger.warning("Could not move locked vector store file %s during archive", item)

    return backup_path


def _embedding_fingerprint(embedding: list[float]) -> str:
    payload = ",".join(f"{float(value):.6f}" for value in embedding)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=8)
def _build_vector_store(persist_directory: str | None) -> Chroma:
    ensure_directories()
    if persist_directory is not None:
        path = Path(persist_directory)
        path.mkdir(parents=True, exist_ok=True)
    else:
        path = None
    return Chroma(
        collection_name=settings.vector_collection_name,
        embedding_function=get_embeddings(),
        collection_configuration={"hnsw": {"space": "cosine"}},
        persist_directory=str(path) if path is not None else None,
    )


def get_vector_store_path() -> Path:
    if VECTOR_STORE_MODE == "memory":
        return Path("in-memory")
    return _read_active_vector_store_path()


def get_vector_store_mode() -> str:
    return VECTOR_STORE_MODE


def get_vector_store() -> Chroma:
    global VECTOR_STORE_MODE

    if VECTOR_STORE_MODE == "memory":
        return _build_vector_store(None)

    persist_path = get_vector_store_path()

    try:
        vector_store = _build_vector_store(str(persist_path))
        VECTOR_STORE_MODE = "persistent"
        return vector_store
    except Exception as exc:
        _build_vector_store.cache_clear()
        backup_path = _archive_vector_store(persist_path)
        recovery_path = _recovery_vector_store_path()
        try:
            logger.warning(
                "Vector store initialization failed. Switching to a clean persistent path %s. "
                "Previous path: %s. Backup path: %s. Error: %s",
                recovery_path,
                persist_path,
                backup_path or "n/a",
                str(exc),
            )
            vector_store = _build_vector_store(str(recovery_path))
            _write_active_vector_store_path(recovery_path)
            VECTOR_STORE_MODE = "persistent"
            return vector_store
        except Exception as recovery_exc:
            logger.warning(
                "Persistent recovery path %s also failed: %s",
                recovery_path,
                str(recovery_exc),
            )

        logger.warning(
            "Persistent vector store is unavailable. Falling back to in-memory Chroma. "
            "Original path: %s. Backup path: %s. Error: %s",
            persist_path,
            backup_path or "n/a",
            str(exc),
        )
        VECTOR_STORE_MODE = "memory"
        try:
            return _build_vector_store(None)
        except Exception as memory_exc:
            raise ExternalServiceError(
                "The vector store is unavailable. Rebuild the knowledge base from the Document Workspace."
            ) from memory_exc


def upsert_documents(documents: list[Document], ids: list[str]) -> list[list[float]]:
    if len(documents) != len(ids):
        raise ExternalServiceError("Document chunk IDs do not match the prepared chunk count.")

    texts = [document.page_content for document in documents]
    metadatas = [document.metadata for document in documents]
    embeddings = get_embeddings().embed_documents(texts)

    if len(embeddings) != len(texts):
        raise ExternalServiceError("Embedding generation returned an unexpected number of vectors.")

    embedding_dimensions = sorted({len(embedding) for embedding in embeddings})
    unique_ids = len(set(ids))
    unique_texts = len({" ".join(text.split()) for text in texts})
    unique_embeddings = len({_embedding_fingerprint(embedding) for embedding in embeddings})
    sources = sorted({str(metadata.get("source", "Unknown")) for metadata in metadatas})

    logger.info(
        "Prepared chunk embeddings sources=%s chunks=%s unique_ids=%s unique_texts=%s "
        "unique_embeddings=%s embedding_dimensions=%s model=%s",
        ",".join(sources),
        len(texts),
        unique_ids,
        unique_texts,
        unique_embeddings,
        embedding_dimensions,
        settings.embedding_model,
    )

    if unique_ids != len(ids):
        logger.warning("Duplicate chunk IDs detected during embedding batch for sources=%s", ",".join(sources))
    if unique_embeddings != len(embeddings):
        logger.warning("Duplicate embeddings detected during embedding batch for sources=%s", ",".join(sources))

    collection = get_vector_store()._collection
    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    logger.info(
        "Vector store upsert completed sources=%s chunks=%s collection_count=%s mode=%s",
        ",".join(sources),
        len(ids),
        collection.count(),
        get_vector_store_mode(),
    )
    return embeddings


def delete_document_chunks(document_id: UUID) -> None:
    vector_store = get_vector_store()
    vector_store.delete(where={"document_id": str(document_id)})
