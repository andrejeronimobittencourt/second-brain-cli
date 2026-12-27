"""Vault session file paths and history load/save."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from brain.core.atomic_io import atomic_write_text

logger = logging.getLogger(__name__)

_SAFE_SESSION_NAME = re.compile(r'[^a-zA-Z0-9._-]+')


def sanitize_session_name(name: str) -> str:
    """Return a filesystem-safe session slug."""
    cleaned = _SAFE_SESSION_NAME.sub('_', name.strip())
    return cleaned or 'session'


def resolve_history_path(
    vault_path: Path,
    history_filename: str,
    session_name: str = '',
) -> Path:
    """
    Resolve where conversation history is stored inside the vault.

    Default: ``{vault}/{history_filename}``.
    Named session: ``{vault}/.agent_sessions/{name}.json``.
    """
    if session_name.strip():
        slug = sanitize_session_name(session_name)
        return vault_path / '.agent_sessions' / f'{slug}.json'
    filename = history_filename.strip() or '.agent_history.json'
    return vault_path / filename


def _try_load_json(path: Path) -> list[dict[str, Any]] | None:
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(raw, list):
        return None
    # Reject injected system-role entries when loading untrusted/shared vaults.
    return [
        message
        for message in raw
        if isinstance(message, dict) and message.get('role') != 'system'
    ]


def _find_temp_recovery_file(path: Path) -> Path | None:
    """Look for a legacy ``.tmp`` file or a ``NamedTemporaryFile`` sibling."""
    legacy_tmp = path.with_suffix(path.suffix + '.tmp')
    if legacy_tmp.is_file():
        return legacy_tmp
    if not path.parent.is_dir():
        return None
    candidates = sorted(
        path.parent.glob(f'.{path.name}.*.tmp'),
        key=lambda candidate: candidate.stat().st_mtime_ns,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _apply_optional_limit(
    messages: list[dict[str, Any]],
    max_messages: int | None,
    truncate_fn: Callable[[list[dict[str, Any]], int], list[dict[str, Any]]] | None,
) -> list[dict[str, Any]]:
    if max_messages is None or max_messages <= 0 or truncate_fn is None:
        return messages
    return truncate_fn(messages, max_messages)


def load_history(
    path: Path,
    *,
    max_messages: int | None = None,
    truncate_fn: Callable[[list[dict[str, Any]], int], list[dict[str, Any]]] | None = None,
    on_error: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Load non-system messages from a JSON array session file."""
    def _report(message: str) -> None:
        if on_error is not None:
            on_error(message)

    if not path.is_file():
        temp_file = _find_temp_recovery_file(path)
        if temp_file is not None:
            recovered = _try_load_json(temp_file)
            if recovered is not None:
                logger.info('Recovered session from temp file %s', temp_file)
                return _apply_optional_limit(recovered, max_messages, truncate_fn)
        return []
    loaded = _try_load_json(path)
    if loaded is None:
        temp_file = _find_temp_recovery_file(path)
        recovered = _try_load_json(temp_file) if temp_file is not None else None
        if recovered is not None:
            _report(
                f"Session file '{path}' is corrupted; recovered from temp copy.",
            )
            return _apply_optional_limit(recovered, max_messages, truncate_fn)
        _report(
            f"Session file '{path}' is corrupted (invalid JSON) and will be ignored.",
        )
        return []
    return _apply_optional_limit(loaded, max_messages, truncate_fn)


def save_history(
    path: Path,
    messages: list[dict[str, Any]],
    *,
    max_messages: int | None = None,
    truncate_fn: Callable[[list[dict[str, Any]], int], list[dict[str, Any]]] | None = None,
    on_error: Callable[[str], None] | None = None,
) -> None:
    """Persist non-system messages as a JSON array (atomic write)."""
    non_system = [message for message in messages if message.get('role') != 'system']
    non_system = _apply_optional_limit(non_system, max_messages, truncate_fn)
    payload = json.dumps(non_system, ensure_ascii=False, indent=2)
    try:
        atomic_write_text(path, payload)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    except OSError as exc:
        if on_error is not None:
            on_error(f'Session could not be saved: {exc}')
