"""Tests for brain.core.session."""

from __future__ import annotations

from pathlib import Path

from brain.core.context_messages import truncate_messages_pair_aware
from brain.core.session import load_history, resolve_history_path, sanitize_session_name, save_history


class TestSessionPaths:
    def test_default_history(self, vault: Path):
        path = resolve_history_path(vault, '.agent_history.json', '')
        assert path == vault / '.agent_history.json'

    def test_named_session(self, vault: Path):
        path = resolve_history_path(vault, '.agent_history.json', 'research')
        assert path == vault / '.agent_sessions' / 'research.json'

    def test_sanitize_session_name(self):
        assert sanitize_session_name('my session!') == 'my_session_'

    def test_sanitize_session_name_does_not_truncate(self):
        long_name = 'session_' + ('a' * 100)
        assert sanitize_session_name(long_name) == long_name


class TestSessionPersistence:
    def test_save_and_load_unlimited(self, vault: Path):
        path = vault / 'test_session.json'
        msgs = [{'role': 'user', 'content': f'msg {i}'} for i in range(250)]
        save_history(path, msgs)
        loaded = load_history(path)
        assert loaded == msgs

    def test_save_and_load_with_optional_limit(self, vault: Path):
        path = vault / 'limited_session.json'
        msgs = [{'role': 'user', 'content': f'msg {i}'} for i in range(10)]
        save_history(path, msgs, max_messages=4, truncate_fn=truncate_messages_pair_aware)
        loaded = load_history(path, max_messages=4, truncate_fn=truncate_messages_pair_aware)
        assert len(loaded) == 4

    def test_atomic_save_valid_json(self, vault: Path):
        path = vault / 'atomic_session.json'
        msgs = [{'role': 'user', 'content': 'test'}]
        save_history(path, msgs)
        assert path.is_file()
        assert not list(vault.glob('*.tmp'))
        raw = path.read_text(encoding='utf-8')
        assert raw.strip().startswith('[')
