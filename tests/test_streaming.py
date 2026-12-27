"""Tests for brain.core.streaming."""

from __future__ import annotations

from brain.core.streaming import merge_stream_content


def test_merge_stream_content_delta_chunks():
    text = merge_stream_content('Hel', 'lo')
    assert text == 'Hello'


def test_merge_stream_content_preserves_repeated_delta_tokens():
    text = merge_stream_content('-', '-')
    assert text == '--'
    text = merge_stream_content('I', 'I')
    assert text == 'II'
    text = merge_stream_content('Hello world', ' ')
    assert text == 'Hello world '


def test_merge_stream_content_cumulative_chunks():
    text = merge_stream_content('Hel', 'Hello', cumulative=True)
    assert text == 'Hello'


def test_merge_stream_content_cumulative_does_not_repeat():
    text = merge_stream_content('Hello', 'Hello', cumulative=True)
    assert text == 'Hello'
