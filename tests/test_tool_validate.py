"""Tests for brain.core.tool_validate."""

from __future__ import annotations

from brain.core.tool_validate import validate_tool_call
from brain.vault.tools import TOOL_MAP


class TestToolValidate:
    def test_rejects_dotdot_path(self):
        err = validate_tool_call('create_folder', {'relative_path': '../evil'}, tool_map=TOOL_MAP)
        assert err is not None
        assert '..' in err

    def test_rejects_empty_note_title(self):
        err = validate_tool_call('read_note', {'note_title': '  '}, tool_map=TOOL_MAP)
        assert err is not None

    def test_delete_without_confirm(self):
        err = validate_tool_call('delete_note', {'note_title': 'X', 'confirm': False}, tool_map=TOOL_MAP)
        assert err is not None
        assert 'confirm' in err

    def test_delete_with_string_confirm(self):
        err = validate_tool_call('delete_note', {'note_title': 'X', 'confirm': 'true'}, tool_map=TOOL_MAP)
        assert err is not None

    def test_read_note_slice_bounds(self):
        assert validate_tool_call('read_note', {'note_title': 'A', 'start_line': 0}, tool_map=TOOL_MAP) is not None
        assert validate_tool_call('read_note', {'note_title': 'A', 'max_lines': -1}, tool_map=TOOL_MAP) is not None
        assert validate_tool_call('read_note', {'note_title': 'A', 'start_line': 1, 'max_lines': 10}, tool_map=TOOL_MAP) is None

    def test_update_frontmatter_requires_dict(self):
        err = validate_tool_call(
            'update_frontmatter',
            {'note_title': 'A', 'metadata': 'tags'},
            tool_map=TOOL_MAP,
        )
        assert err is not None

    def test_rejects_unknown_argument(self):
        err = validate_tool_call(
            'read_note',
            {'note_title': 'A', 'bogus': 123},
            tool_map=TOOL_MAP,
        )
        assert err is not None
        assert 'bogus' in err

    def test_edit_note_requires_string_content(self):
        err = validate_tool_call(
            'edit_note',
            {'note_title': 'A', 'content': 42},
            tool_map=TOOL_MAP,
        )
        assert err is not None
        assert 'content' in err

    def test_patch_note_validation(self):
        assert validate_tool_call(
            'patch_note',
            {'note_title': 'A', 'old_text': 'old', 'new_text': 'new'},
            tool_map=TOOL_MAP,
        ) is None
        assert validate_tool_call(
            'patch_note',
            {'note_title': 'A', 'old_text': '', 'new_text': 'new'},
            tool_map=TOOL_MAP,
        ) is not None
