"""Runtime context appended to the system prompt (date, vault root)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


def system_context_footer(*, vault_path: Path, now: datetime | None = None) -> str:
    """
    Build stable daily footer lines for the system message.

    Uses the date only (no HH:MM:SS) so the system message prefix stays stable
    across turns within a day and preserves Ollama's KV prompt cache. Call the
    ``get_current_time`` tool when exact time-of-day is needed.
    """
    # KV cache: Key-Value cache — stored model attention state that speeds up repeated prefixes.
    clock = now or datetime.now().astimezone()
    date_str = clock.strftime('%Y-%m-%d')
    tz = clock.strftime('%Z')
    offset = clock.strftime('%z')
    tz_part = tz if tz else offset
    if tz and offset and tz != offset:
        tz_part = f'{tz}, {offset}'
    root = vault_path.resolve()
    return (
        f'Current local date: {date_str} ({tz_part})\n'
        f'Vault root: {root.as_posix()}'
    )
