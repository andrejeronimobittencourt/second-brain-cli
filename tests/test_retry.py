"""Tests for brain.core.retry."""

from __future__ import annotations

import time

import pytest

from brain.core.defaults import RetryPolicy
from brain.core.retry import call_with_timeout, is_retryable_connection_error, retry_call


class TestRetryableErrors:
    def test_connection_error(self):
        assert is_retryable_connection_error(ConnectionError('refused'))

    def test_non_retryable(self):
        assert not is_retryable_connection_error(ValueError('bad arg'))

    def test_numeric_substring_not_retryable(self):
        assert not is_retryable_connection_error(RuntimeError('note 5023 missing'))


class TestRetryCall:
    def test_succeeds_first_try(self):
        calls = {'count': 0}

        def fn() -> str:
            calls['count'] += 1
            return 'ok'

        assert retry_call(fn, RetryPolicy(enabled=True, max_attempts=3)) == 'ok'
        assert calls['count'] == 1

    def test_retries_then_succeeds(self):
        calls = {'count': 0}

        def fn() -> str:
            calls['count'] += 1
            if calls['count'] < 2:
                raise ConnectionError('refused')
            return 'ok'

        policy = RetryPolicy(enabled=True, max_attempts=3, base_delay_ms=1, max_delay_ms=2)
        assert retry_call(fn, policy) == 'ok'
        assert calls['count'] == 2

    def test_raises_after_max_attempts(self):
        def fn() -> None:
            raise ConnectionError('refused')

        policy = RetryPolicy(enabled=True, max_attempts=2, base_delay_ms=1, max_delay_ms=2)
        with pytest.raises(ConnectionError):
            retry_call(fn, policy)


class TestCallWithTimeout:
    def test_returns_promptly_on_timeout(self):
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            call_with_timeout(lambda: time.sleep(1.5), 0.05)
        elapsed = time.monotonic() - start
        assert elapsed < 0.6
