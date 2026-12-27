"""Tests for brain.vault.catalog SQLite search indexing."""

from __future__ import annotations

from brain.vault.catalog import cache_db_path, get_vault_catalog
from brain.vault.tools import create_note, edit_note, search_notes


class TestSearchIndex:
    def test_search_builds_sqlite_cache_outside_vault(self, ctx, vault):
        get_vault_catalog().invalidate()
        result = search_notes('Hello')
        assert result.success
        db_path = cache_db_path(vault)
        assert db_path.is_file()
        assert not (vault / '.agent_search_index.json').exists()

    def test_edit_before_search_does_not_wipe_vault_index(self, ctx, vault):
        """Regression guard: mutating one note before the first search keeps all notes."""
        get_vault_catalog().invalidate()
        create_note('Fresh', 'brand new xyzzy note')
        edit_note('Fresh', 'extra text', mode='append')
        # Existing Note A must still be found on the first search after mutations.
        assert 'Note A.md' in search_notes('Hello world').message
        assert 'Fresh.md' in search_notes('xyzzy').message
