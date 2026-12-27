"""Vault note iteration helpers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from brain.vault.paths import assert_in_vault, is_hidden_vault_path, vault_root


def iter_vault_notes() -> Iterator[Path]:
    """Yield sorted non-hidden ``.md`` notes inside the vault (real paths)."""
    root = vault_root()
    discovered: list[Path] = []
    for current_dir, dir_names, file_names in os.walk(root):
        # Skip hidden directories (e.g. .git, .obsidian, .trash) before descending.
        dir_names[:] = sorted(name for name in dir_names if not name.startswith('.'))
        current_path = Path(current_dir)
        for file_name in sorted(file_names):
            if file_name.startswith('.') or not file_name.lower().endswith('.md'):
                continue
            candidate = current_path / file_name
            try:
                rel = candidate.relative_to(root)
            except ValueError:
                continue
            if is_hidden_vault_path(rel):
                continue
            try:
                discovered.append(assert_in_vault(candidate))
            except ValueError:
                continue
    for path in sorted(discovered):
        yield path
