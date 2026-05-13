from __future__ import annotations

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .utils.logger import logger


class AppError(Exception):
    def __init__(self, detail: str, *, status_code: int = 500, code: str = "application_error"):
        self.detail = detail
        self.status_code = status_code
        self.code = code
        super().__init__(detail)


class ConflictError(AppError):
    def __init__(self, detail: str):
        super().__init__(detail, status_code=409, code="conflict")


class NotFoundError(AppError):
    def __init__(self, detail: str):
        super().__init__(detail, status_code=404, code="not_found")


class ExternalServiceError(AppError):
    def __init__(self, detail: str):
        super().__init__(detail, status_code=503, code="external_service_unavailable")


class ExternalServiceTimeoutError(AppError):
    def __init__(self, detail: str):
        super().__init__(detail, status_code=504, code="external_service_timeout")


class DocumentProcessingError(AppError):
    def __init__(self, detail: str):
        super().__init__(detail, status_code=422, code="document_processing_error")


HTTP_STATUS_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "permission_denied",
    404: "not_found",
    409: "conflict",
    422: "validation_error",
    503: "external_service_unavailable",
    504: "external_service_timeout",
    500: "internal_server_error",
}


def _json_safe(value):
    if isinstance(value, BaseException):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value


def _serialize_validation_errors(exc: RequestValidationError) -> list[dict]:
    serialized_errors: list[dict] = []
    for error in exc.errors():
        serialized_errors.append(
            {
                "type": error.get("type"),
                "loc": list(error.get("loc", ())),
                "msg": error.get("msg"),
                "input": _json_safe(error.get("input")),
                "ctx": _json_safe(error.get("ctx", {})),
            }
        )
    return serialized_errors


def _get_request_id(request: Request) -> str | None:
    return getattr(getattr(request, "state", None), "request_id", None)


def _normalize_http_exception_detail(detail):
    if isinstance(detail, dict):
        message = detail.get("detail") or detail.get("message") or ""
        code = detail.get("code")
        extra = {
            str(key): _json_safe(value)
            for key, value in detail.items()
            if key not in {"detail", "message", "code"}
        }
        return str(message).strip() or "Request failed", code, extra

    return _json_safe(detail), None, {}


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    request_id = _get_request_id(request)
    content = {"detail": exc.detail, "code": exc.code}
    if request_id:
        content["request_id"] = request_id
    return JSONResponse(
        status_code=exc.status_code,
        content=content,
    )


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    detail, code, extra = _normalize_http_exception_detail(exc.detail)
    content = {
        "detail": detail,
        "code": code or HTTP_STATUS_CODES.get(exc.status_code, "http_error"),
    }
    if extra:
        content.update(extra)
    request_id = _get_request_id(request)
    if request_id:
        content["request_id"] = request_id
    return JSONResponse(
        status_code=exc.status_code,
        content=content,
        headers=exc.headers,
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = _serialize_validation_errors(exc)
    content = {
        "detail": "Validation error",
        "code": "validation_error",
        "errors": errors,
    }
    request_id = _get_request_id(request)
    if request_id:
        content["request_id"] = request_id
    return JSONResponse(
        status_code=422,
        content=content,
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled application error", exc_info=exc)
    content = {
        "detail": "Internal server error",
        "code": "internal_server_error",
    }
    request_id = _get_request_id(request)
    if request_id:
        content["request_id"] = request_id
    return JSONResponse(
        status_code=500,
        content=content,
    )
