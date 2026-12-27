"""Signature-driven pre-flight validation for Ollama tool calls."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from brain.core.context import get_context

_NON_EMPTY_STRING_FIELDS: dict[str, tuple[str, ...]] = {
    'read_note': ('note_title',),
    'create_note': ('note_title',),
    'edit_note': ('note_title',),
    'patch_note': ('note_title', 'old_text'),
    'move_note': ('note_title',),
    'rename_note': ('note_title', 'new_title'),
    'delete_note': ('note_title',),
    'get_backlinks': ('note_title',),
    'update_frontmatter': ('note_title',),
    'create_folder': ('relative_path',),
    'delete_folder': ('relative_path',),
    'read_image': ('relative_path',),
    'search_notes': ('query',),
    'search_by_tag': ('tag',),
}

_REQUIRED_RELATIVE_PATH_FIELDS: dict[str, tuple[str, ...]] = {
    'create_folder': ('relative_path',),
    'delete_folder': ('relative_path',),
    'read_image': ('relative_path',),
}

_OPTIONAL_RELATIVE_PATH_FIELDS: dict[str, tuple[str, ...]] = {
    'list_directory': ('relative_path',),
    'create_note': ('folder',),
    'move_note': ('destination_folder',),
}

_EDIT_MODES: frozenset[str] = frozenset({'append', 'prepend', 'overwrite'})
_VISION_MODES: frozenset[str] = frozenset({'ocr', 'describe', 'full'})


def _max_arg_chars() -> int:
    return get_context().defaults.limits.max_tool_arg_chars


def _validate_vault_relative(value: Any, field_name: str) -> str | None:
    if not isinstance(value, str):
        return f'{field_name} must be a string.'
    max_chars = _max_arg_chars()
    if len(value) > max_chars:
        return f'{field_name} exceeds maximum length ({max_chars} characters).'
    stripped = value.strip()
    if value and not stripped:
        return f'{field_name} must not be whitespace only.'
    normalized = stripped.replace('\\', '/')
    if normalized.startswith('/'):
        return f'{field_name} must be vault-relative, not an absolute path.'
    parts = [part for part in normalized.split('/') if part]
    if '..' in parts:
        return f'{field_name} must not contain parent-directory segments (..).'
    return None


def _require_non_empty_str(args: dict[str, Any], field_name: str) -> str | None:
    value = args.get(field_name)
    if not isinstance(value, str) or not value.strip():
        return f'{field_name} must be a non-empty string.'
    max_chars = _max_arg_chars()
    if field_name != 'old_text' and len(value) > max_chars:
        return f'{field_name} exceeds maximum length ({max_chars} characters).'
    return None


def _validate_signature(
    tool_fn: Callable[..., Any],
    args: dict[str, Any],
) -> str | None:
    """Reject unknown keyword arguments and missing required parameters."""
    signature = inspect.signature(tool_fn)
    accepts_var_kw = any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )
    if not accepts_var_kw:
        unknown = sorted(set(args) - set(signature.parameters))
        if unknown:
            return f'Unknown argument(s): {", ".join(unknown)}.'

    for param_name, param in signature.parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if param.default is inspect.Parameter.empty and param_name not in args:
            return f'Missing required argument: {param_name}.'
    return None


def validate_tool_call(
    name: str,
    args: dict[str, Any],
    *,
    tool_map: dict[str, Callable[..., Any]] | None = None,
) -> str | None:
    """
    Validate tool arguments before dispatch.

    Checks the target tool's Python signature (when available in *tool_map* or
    ``brain.vault.tools.TOOL_MAP``) plus domain-specific path and value rules.
    Returns an error string for the model, or ``None`` if valid.
    """
    if not isinstance(args, dict):
        return 'Tool arguments must be a JSON object.'

    if tool_map is not None and name in tool_map:
        sig_error = _validate_signature(tool_map[name], args)
        if sig_error:
            return sig_error

    for field_name in _NON_EMPTY_STRING_FIELDS.get(name, ()):
        err = _require_non_empty_str(args, field_name)
        if err:
            return err

    for field_name in _REQUIRED_RELATIVE_PATH_FIELDS.get(name, ()):
        err = _validate_vault_relative(args.get(field_name), field_name)
        if err:
            return err

    for field_name in _OPTIONAL_RELATIVE_PATH_FIELDS.get(name, ()):
        if field_name in args and args[field_name] is not None:
            value = args[field_name]
            if not isinstance(value, str):
                return f'{field_name} must be a string.'
            if value.strip():
                err = _validate_vault_relative(value, field_name)
                if err:
                    return err

    if name == 'read_note':
        start_line = args.get('start_line', 1)
        max_lines = args.get('max_lines', 0)
        if not isinstance(start_line, int) or isinstance(start_line, bool):
            return 'start_line must be an integer.'
        if not isinstance(max_lines, int) or isinstance(max_lines, bool):
            return 'max_lines must be an integer.'
        if start_line < 1:
            return 'start_line must be >= 1.'
        if max_lines < 0:
            return 'max_lines must be >= 0.'

    if name in {'create_note', 'edit_note'}:
        if not isinstance(args.get('content'), str):
            return 'content must be a string.'

    if name == 'patch_note':
        if not isinstance(args.get('new_text'), str):
            return 'new_text must be a string.'

    if name == 'edit_note':
        mode = args.get('mode', 'append')
        if not isinstance(mode, str) or mode not in _EDIT_MODES:
            valid = ', '.join(sorted(_EDIT_MODES))
            return f'mode must be one of: {valid}.'

    if name == 'read_image':
        mode = args.get('mode', 'full')
        if not isinstance(mode, str) or mode not in _VISION_MODES:
            valid = ', '.join(sorted(_VISION_MODES))
            return f'mode must be one of: {valid}.'

    if name in {'delete_note', 'delete_folder'}:
        if args.get('confirm', False) is not True:
            return (
                f'{name} requires confirm=true (boolean true) after explicit user '
                'confirmation.'
            )

    if name == 'update_frontmatter':
        if not isinstance(args.get('metadata'), dict):
            return 'metadata must be a JSON object (dict).'

    return None
