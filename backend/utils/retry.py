from __future__ import annotations

from collections.abc import Callable
from time import sleep
from typing import TypeVar

from ..config import settings
from .logger import logger


T = TypeVar("T")


def run_with_retry(
    operation: Callable[[], T],
    *,
    operation_name: str,
    attempts: int | None = None,
    delay_seconds: float | None = None,
) -> T:
    max_attempts = attempts or settings.external_service_max_retries
    base_delay = delay_seconds or settings.external_service_retry_delay_seconds
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except Exception as exc:  # pragma: no cover - exercised through callers
            last_error = exc
            if attempt >= max_attempts:
                break

            logger.warning(
                "%s failed on attempt %s/%s: %s",
                operation_name,
                attempt,
                max_attempts,
                str(exc),
            )
            sleep(base_delay * attempt)

    assert last_error is not None
    raise last_error
