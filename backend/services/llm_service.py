from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from time import perf_counter
from typing import Final, TypeVar

import httpx
from langchain_ollama import OllamaLLM
from ollama import ResponseError

from ..config import settings
from ..exceptions import ExternalServiceError, ExternalServiceTimeoutError
from ..utils.logger import logger


T = TypeVar("T")

LLM_REQUEST_TIMEOUT_SECONDS: Final[float] = float(settings.llm_request_timeout_seconds)
LLM_MAX_RETRIES: Final[int] = settings.llm_max_retries
LLM_RETRY_DELAY_SECONDS: Final[float] = settings.llm_retry_delay_seconds


_LLM = OllamaLLM(
    base_url=settings.ollama_base_url,
    model=settings.llm_model,
    temperature=settings.llm_temperature,
    num_predict=settings.llm_max_tokens,
    num_ctx=settings.llm_num_ctx,
    keep_alive=settings.llm_keep_alive,
    client_kwargs={"timeout": LLM_REQUEST_TIMEOUT_SECONDS},
)


def get_llm() -> OllamaLLM:
    return _LLM


def _timeout_message() -> str:
    return f"LLM request timed out after {int(LLM_REQUEST_TIMEOUT_SECONDS)} seconds."


def _log_context(*, request_id: str | None, session_id: str | None, prompt_chars: int, stream: bool) -> str:
    return (
        f"model={settings.llm_model} stream={stream} timeout={int(LLM_REQUEST_TIMEOUT_SECONDS)}s "
        f"max_tokens={settings.llm_max_tokens} prompt_chars={prompt_chars} "
        f"session_id={session_id or 'n/a'} request_id={request_id or 'n/a'}"
    )


def _is_retryable_exception(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return False
    if isinstance(exc, (ConnectionError, httpx.ConnectError, httpx.NetworkError)):
        return True
    if isinstance(exc, ResponseError):
        error_text = str(exc.error).lower()
        if exc.status_code in {400, 404}:
            return False
        if "more system memory" in error_text or "model not found" in error_text:
            return False
        return exc.status_code >= 500
    return False


def _translate_llm_exception(exc: Exception) -> ExternalServiceError:
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return ExternalServiceTimeoutError(_timeout_message())
    if isinstance(exc, (ConnectionError, httpx.ConnectError, httpx.NetworkError)):
        return ExternalServiceError("Failed to reach the local Ollama service. Verify Ollama is running.")
    if isinstance(exc, ResponseError):
        error_text = str(exc.error).strip()
        lowered = error_text.lower()
        if "more system memory" in lowered:
            return ExternalServiceError(
                "The local Ollama model is overloaded. Please try again in a moment."
            )
        return ExternalServiceError(
            f"Ollama could not complete the request: {error_text}"
        )
    return ExternalServiceError("Failed to generate a response. Verify Ollama is running and reachable.")


async def _run_with_retry(
    operation: Callable[[], Awaitable[T]],
    *,
    operation_name: str,
    request_id: str | None,
    session_id: str | None,
    prompt_chars: int,
    stream: bool,
) -> T:
    log_context = _log_context(
        request_id=request_id,
        session_id=session_id,
        prompt_chars=prompt_chars,
        stream=stream,
    )
    last_error: Exception | None = None

    for attempt in range(1, LLM_MAX_RETRIES + 1):
        started_at = perf_counter()
        logger.info(
            "LLM request started operation=%s attempt=%s/%s %s",
            operation_name,
            attempt,
            LLM_MAX_RETRIES,
            log_context,
        )
        try:
            result = await operation()
            duration_ms = (perf_counter() - started_at) * 1000
            logger.info(
                "LLM request completed operation=%s attempt=%s duration_ms=%.2f %s",
                operation_name,
                attempt,
                duration_ms,
                log_context,
            )
            return result
        except Exception as exc:
            last_error = exc
            duration_ms = (perf_counter() - started_at) * 1000
            should_retry = attempt < LLM_MAX_RETRIES and _is_retryable_exception(exc)
            if should_retry:
                logger.warning(
                    "LLM request failed operation=%s attempt=%s/%s duration_ms=%.2f retrying=true error=%s %s",
                    operation_name,
                    attempt,
                    LLM_MAX_RETRIES,
                    duration_ms,
                    str(exc),
                    log_context,
                )
                await asyncio.sleep(LLM_RETRY_DELAY_SECONDS * attempt)
                continue

            if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                logger.warning(
                    "LLM request timed out operation=%s duration_ms=%.2f %s",
                    operation_name,
                    duration_ms,
                    log_context,
                )
            else:
                logger.exception(
                    "LLM request failed operation=%s attempt=%s duration_ms=%.2f %s",
                    operation_name,
                    attempt,
                    duration_ms,
                    log_context,
                    exc_info=exc,
                )
            break

    assert last_error is not None
    raise _translate_llm_exception(last_error) from last_error


async def generate_text(
    prompt: str,
    *,
    request_id: str | None = None,
    session_id: str | None = None,
) -> str:
    prompt_chars = len(prompt)

    async def _invoke() -> str:
        async with asyncio.timeout(LLM_REQUEST_TIMEOUT_SECONDS):
            response = await get_llm().ainvoke(prompt)
        response_text = str(response).strip()
        if not response_text:
            raise ExternalServiceError("LLM returned an empty response.")
        return response_text

    return await _run_with_retry(
        _invoke,
        operation_name="ollama.ainvoke",
        request_id=request_id,
        session_id=session_id,
        prompt_chars=prompt_chars,
        stream=False,
    )


async def stream_text(
    prompt: str,
    *,
    request_id: str | None = None,
    session_id: str | None = None,
) -> AsyncIterator[str]:
    prompt_chars = len(prompt)
    log_context = _log_context(
        request_id=request_id,
        session_id=session_id,
        prompt_chars=prompt_chars,
        stream=True,
    )

    for attempt in range(1, LLM_MAX_RETRIES + 1):
        started_at = perf_counter()
        emitted_any_token = False
        logger.info(
            "LLM stream started operation=ollama.astream attempt=%s/%s %s",
            attempt,
            LLM_MAX_RETRIES,
            log_context,
        )
        try:
            async with asyncio.timeout(LLM_REQUEST_TIMEOUT_SECONDS):
                async for chunk in get_llm().astream(prompt):
                    token = str(chunk)
                    if not token:
                        continue
                    emitted_any_token = True
                    yield token

            duration_ms = (perf_counter() - started_at) * 1000
            logger.info(
                "LLM stream completed attempt=%s duration_ms=%.2f %s",
                attempt,
                duration_ms,
                log_context,
            )
            return
        except Exception as exc:
            duration_ms = (perf_counter() - started_at) * 1000
            should_retry = (
                not emitted_any_token
                and attempt < LLM_MAX_RETRIES
                and _is_retryable_exception(exc)
            )
            if should_retry:
                logger.warning(
                    "LLM stream failed attempt=%s/%s duration_ms=%.2f retrying=true error=%s %s",
                    attempt,
                    LLM_MAX_RETRIES,
                    duration_ms,
                    str(exc),
                    log_context,
                )
                await asyncio.sleep(LLM_RETRY_DELAY_SECONDS * attempt)
                continue

            if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                logger.warning(
                    "LLM stream timed out duration_ms=%.2f %s",
                    duration_ms,
                    log_context,
                )
            else:
                logger.exception(
                    "LLM stream failed attempt=%s duration_ms=%.2f %s",
                    attempt,
                    duration_ms,
                    log_context,
                    exc_info=exc,
                )
            raise _translate_llm_exception(exc) from exc


async def ping_llm() -> None:
    async_client = getattr(get_llm(), "_async_client", None)
    if async_client is None:
        raise ExternalServiceError("The LLM async client is not initialized.")

    try:
        async with asyncio.timeout(LLM_REQUEST_TIMEOUT_SECONDS):
            await async_client.show(settings.llm_model)
    except Exception as exc:
        raise _translate_llm_exception(exc) from exc
