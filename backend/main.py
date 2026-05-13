from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .database import SessionLocal, check_database_connection, init_db
from .exceptions import (
    AppError,
    app_error_handler,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from .models import HRDocument
from .routers import auth, chat, documents
from .schemas import HealthResponse
from .services.llm_service import ping_llm
from .services.rag_service import synchronize_vector_store
from .services.vector_store import get_vector_store, get_vector_store_mode, get_vector_store_path
from .utils.helpers import ensure_directories
from .utils.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up HR Chatbot backend")
    ensure_directories()
    init_db()
    check_database_connection()
    try:
        vector_store = get_vector_store()
        with SessionLocal() as db:
            embedded_documents = (
                db.query(HRDocument)
                .filter(HRDocument.is_embedded.is_(True))
                .count()
            )
            if embedded_documents > 0 and (get_vector_store_mode() == "memory" or vector_store._collection.count() == 0):
                rebuilt_count = synchronize_vector_store(db)
                logger.info("Rebuilt vector index for %s documents during startup", rebuilt_count)
    except Exception as exc:
        logger.warning("Vector store warm-up failed during startup: %s", str(exc))
    if settings.secret_key == "change-me-to-a-long-random-secret":
        logger.warning("Using the default SECRET_KEY. Replace it before deploying to production.")
    logger.info("Backend startup completed successfully")
    yield
    logger.info("Shutting down HR Chatbot backend")


app = FastAPI(
    title="HR Chatbot API",
    description="AI-powered HR assistant using FastAPI, JWT auth, and RAG services",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=None if settings.is_production else settings.cors_origin_regex,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept", "Origin"],
    expose_headers=["WWW-Authenticate", "X-Request-ID"],
)


@app.middleware("http")
async def attach_request_context(request, call_next):
    request.state.request_id = request.headers.get("X-Request-ID") or uuid4().hex
    started_at = perf_counter()
    client_host = request.client.host if request.client else "unknown"
    logger.info(
        "Request started method=%s path=%s client=%s request_id=%s",
        request.method,
        request.url.path,
        client_host,
        request.state.request_id,
    )
    try:
        response = await call_next(request)
    except Exception as exc:
        duration_ms = (perf_counter() - started_at) * 1000
        logger.error(
            "Request failed method=%s path=%s client=%s duration_ms=%.2f request_id=%s error=%s",
            request.method,
            request.url.path,
            client_host,
            duration_ms,
            request.state.request_id,
            exc.__class__.__name__,
        )
        raise

    response.headers["X-Request-ID"] = request.state.request_id
    duration_ms = (perf_counter() - started_at) * 1000
    logger.info(
        "Request completed method=%s path=%s status=%s duration_ms=%.2f request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        request.state.request_id,
    )
    return response

app.add_exception_handler(AppError, app_error_handler)
app.add_exception_handler(HTTPException, http_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)

app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(documents.router)


@app.get("/")
def root():
    return {
        "message": "HR Chatbot API",
        "version": "1.1.0",
        "status": "running",
        "docs_url": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    database_status = "ok"
    vector_store_status = "ok"
    llm_status = "ok"
    embedded_documents = 0
    knowledge_base_message: str | None = None
    llm_message: str | None = None
    try:
        check_database_connection()
        with SessionLocal() as db:
            embedded_documents = (
                db.query(HRDocument)
                .filter(HRDocument.is_embedded.is_(True))
                .count()
            )
    except Exception:
        database_status = "error"

    try:
        get_vector_store()
        vector_store_status = get_vector_store_mode()
    except Exception:
        vector_store_status = "error"

    try:
        await ping_llm()
    except Exception as exc:
        llm_status = "error"
        llm_message = str(exc)

    vector_store_healthy = vector_store_status != "error"
    llm_healthy = llm_status == "ok"
    overall_status = "healthy" if database_status == "ok" and vector_store_healthy and llm_healthy else "degraded"
    knowledge_base_ready = database_status == "ok" and vector_store_healthy and llm_healthy and embedded_documents > 0
    if database_status != "ok":
        knowledge_base_message = "Database connection failed."
    elif not vector_store_healthy:
        knowledge_base_message = "The vector store is unavailable."
    elif not llm_healthy:
        knowledge_base_message = "The language model is unavailable."
    elif embedded_documents == 0:
        knowledge_base_message = "No HR documents are indexed yet."

    return HealthResponse(
        status=overall_status,
        database=database_status,
        vector_store=vector_store_status,
        llm=llm_status,
        llm_model=settings.llm_model,
        llm_message=llm_message,
        vector_store_path=str(get_vector_store_path()),
        embedded_documents=embedded_documents,
        knowledge_base_ready=knowledge_base_ready,
        knowledge_base_message=knowledge_base_message,
    )
