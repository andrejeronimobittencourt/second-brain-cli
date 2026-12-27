"""Retry wrapper and non-blocking timeout for transient local Ollama failures."""

from __future__ import annotations

import concurrent.futures
import logging
import time
from collections.abc import Callable
from typing import TypeVar

from brain.core.defaults import RetryPolicy

logger = logging.getLogger(__name__)

ResultType = TypeVar('ResultType')

_RETRYABLE_ERRNOS = frozenset({
    54,     # ECONNRESET on macOS/BSD
    104,    # ECONNRESET on Linux
    111,    # ECONNREFUSED on Linux
    10061,  # WSAECONNREFUSED on Windows
})

_RETRYABLE_MESSAGE_PHRASES = (
    'connection refused',
    'connection reset',
    'connection aborted',
    'failed to connect',
    'timed out',
    'temporarily unavailable',
    '502 bad gateway',
    '503 service unavailable',
    'status code: 502',
    'status code: 503',
)


def is_retryable_connection_error(exc: BaseException) -> bool:
    """
    Return True for local connection blips worth retrying.

    Does not retry context overflow or application logic errors.
    """
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, OSError) and getattr(exc, 'errno', None) in _RETRYABLE_ERRNOS:
        return True
    message = str(exc).lower()
    return any(phrase in message for phrase in _RETRYABLE_MESSAGE_PHRASES)


def retry_call(fn: Callable[[], ResultType], policy: RetryPolicy) -> ResultType:
    """
    Call *fn* up to ``policy.max_attempts`` times with exponential backoff.

    Re-raises the last exception when all attempts fail.
    """
    if not policy.enabled or policy.max_attempts < 2:
        return fn()

    delay_ms = policy.base_delay_ms
    last_exception: Exception | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exception = exc
            if not is_retryable_connection_error(exc):
                raise
            if attempt >= policy.max_attempts:
                break
            logger.warning(
                'Ollama call failed (attempt %d/%d): %s — retrying in %dms',
                attempt,
                policy.max_attempts,
                exc,
                delay_ms,
            )
            time.sleep(delay_ms / 1000.0)
            delay_ms = min(delay_ms * 2, policy.max_delay_ms)

    assert last_exception is not None
    raise last_exception


def call_with_timeout(fn: Callable[[], ResultType], seconds: float) -> ResultType:
    """
    Run blocking *fn* on a worker thread with a wall-clock timeout.

    Raises ``TimeoutError`` immediately when *seconds* elapse without blocking
    on shutdown of a hung worker thread.
    """
    if seconds <= 0:
        return fn()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=seconds)
    except concurrent.futures.TimeoutError as exc:
        raise TimeoutError(
            f'Operation timed out after {seconds:g}s',
        ) from exc
    finally:
        # Do not wait for a stuck thread so timeout actually returns promptly.
        executor.shutdown(wait=False, cancel_futures=True)
