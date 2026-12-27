"""Ollama-callable vault tools (module-level functions for schema introspection)."""

# Note: do not use ``from __future__ import annotations`` here. The Ollama client
# builds Pydantic tool schemas from signatures; postponed annotations break
# ``dict[str, Any]`` on ``update_frontmatter`` (PydanticUserError: class not fully defined).

import base64
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Optional

from brain.core.atomic_io import atomic_write_text
from brain.core.context import get_context
from brain.core.messages import msg_to_dict
from brain.core.retry import call_with_timeout
from brain.vault.catalog import get_vault_catalog
from brain.vault.frontmatter import (
    YAML_AVAILABLE,
    parse_frontmatter,
    serialize_frontmatter,
)
from brain.vault.notes import iter_vault_notes
from brain.vault.paths import (
    assert_in_vault,
    is_hidden_vault_path,
    reject_parent_segments,
    resolve_in_vault,
    vault_root,
)

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Structured return value for every tool function."""

    success: bool
    message: str

    def __str__(self) -> str:
        return self.message


# ---------------------------------------------------------------------------
# Vault helpers
# ---------------------------------------------------------------------------

def _vault() -> Path:
    return vault_root()


def _catalog():
    return get_vault_catalog()


def _encoding() -> str:
    return get_context().user.note_encoding or 'utf-8'


def _read_vault_text(path: Path) -> str:
    """Read a vault file, replacing un-decodable bytes with \\ufffd.

    ``errors='replace'`` stops invalid bytes from becoming lone surrogates
    that crash JSON serialisation later.
    """
    return path.read_text(encoding=_encoding(), errors='replace')


def _image_suffixes() -> frozenset[str]:
    return frozenset(ext.lower() for ext in get_context().defaults.files.image_extensions)


def _ensure_md(title: str) -> str:
    cleaned = title.strip()
    return cleaned if cleaned.lower().endswith('.md') else f'{cleaned}.md'


# ---------------------------------------------------------------------------
# Note path resolution
# ---------------------------------------------------------------------------

def _resolve_note_or_error(note_ref: str) -> tuple[Optional[Path], Optional[ToolResult]]:
    """
    Resolve a note reference to ``(path, None)`` or ``(None, error_result)``.

    Accepts either a vault-relative path (contains ``/`` or ends with ``.md``)
    or a bare note title. Ambiguous bare titles matching multiple folders return
    an explicit disambiguation error instead of picking arbitrarily.
    """
    raw = note_ref.strip().replace('\\', '/').lstrip('/')
    if not raw:
        return None, ToolResult(False, f"Note '{note_ref}' not found.")

    path_shaped = ('/' in raw) or raw.lower().endswith('.md')
    if path_shaped:
        rel = raw if raw.lower().endswith('.md') else f'{raw}.md'
        if reject_parent_segments(rel):
            return None, ToolResult(False, 'Access denied: path escapes the vault boundary.')
        candidate = resolve_in_vault(rel)
        if candidate is None:
            return None, ToolResult(False, 'Access denied: path escapes the vault boundary.')
        if not candidate.is_file():
            return None, ToolResult(
                False,
                f"Note '{note_ref}' not found. Use list_directory, then pass "
                'either the file name or the full vault-relative path (e.g. Subject/Topic/Name).',
            )
        return candidate, None

    matches = _catalog().find_all_by_title(raw)
    if not matches:
        return None, ToolResult(
            False,
            f"Note '{note_ref}' not found. Use list_directory, then pass "
            'either the file name or the full vault-relative path (e.g. Subject/Topic/Name).',
        )
    if len(matches) > 1:
        root = _vault()
        options = ', '.join(sorted(m.relative_to(root).as_posix() for m in matches))
        return None, ToolResult(
            False,
            f"Multiple notes named '{note_ref}' found: {options}. "
            'Pass the full vault-relative path to disambiguate.',
        )
    return matches[0], None


def _normalize_folder_path(relative_path: str) -> str:
    return relative_path.strip().replace('\\', '/').strip('/')


def _resolve_folder_path(relative_path: str) -> Optional[Path]:
    """Resolve a vault-relative directory path (empty string → vault root)."""
    raw = _normalize_folder_path(relative_path)
    if not raw:
        return _vault()
    if reject_parent_segments(raw):
        return None
    return resolve_in_vault(raw)


def _require_existing_folder(folder: str) -> tuple[Optional[Path], Optional[ToolResult]]:
    """Return ``(directory, None)`` or ``(None, error)`` when *folder* is missing."""
    raw = _normalize_folder_path(folder)
    if not raw:
        return _vault(), None
    path = _resolve_folder_path(folder)
    if path is None:
        return None, ToolResult(
            False,
            'Access denied: path escapes the vault boundary.',
        )
    if not path.exists():
        return None, ToolResult(
            False,
            f"Folder '{folder}' does not exist. Use create_folder first.",
        )
    if not path.is_dir():
        return None, ToolResult(
            False,
            f"'{folder}' is not a folder.",
        )
    return path, None


# ---------------------------------------------------------------------------
# Wikilink helpers
# ---------------------------------------------------------------------------

def _extract_wikilinks(content: str) -> list[str]:
    return list(dict.fromkeys(
        re.findall(r'\[\[([^\]|#\n]+?)(?:\|[^\]]+)?\]\]', content),
    ))


# ---------------------------------------------------------------------------
# Vision helpers
# ---------------------------------------------------------------------------

def active_vision_model() -> str:
    """
    Resolve the active vision model with the following precedence:
    ``--vision-model`` CLI / ``/vision-model`` session override →
    ``OLLAMA_VISION_MODEL`` env → ``ollama_vision_model`` user JSON → main chat model.
    """
    ctx = get_context()
    candidates = (
        ctx.vision_model_override.strip(),
        os.environ.get('OLLAMA_VISION_MODEL', '').strip(),
        (ctx.user.ollama_vision_model or '').strip(),
        (ctx.user.ollama_model or '').strip(),
    )
    for candidate in candidates:
        if candidate:
            return candidate
    return ''


_VISION_MODE_NAMES: Final[tuple[str, ...]] = ('ocr', 'describe', 'full')


def _vision_prompt(mode: str) -> Optional[str]:
    """Return the vision prompt for *mode*, or ``None`` if the mode is unknown."""
    vision = get_context().defaults.vision
    prompts: dict[str, str] = {
        'ocr': vision.ocr,
        'describe': vision.describe,
        'full': vision.full,
    }
    return prompts.get(mode)


# ---------------------------------------------------------------------------
# Tool functions
# ---------------------------------------------------------------------------

def get_current_time() -> ToolResult:
    """Return the current local date, time-of-day, and timezone."""
    clock = datetime.now().astimezone()
    formatted = clock.strftime('%Y-%m-%d %H:%M:%S')
    tz = clock.strftime('%Z')
    offset = clock.strftime('%z')
    tz_part = f'{tz}, {offset}' if tz and offset and tz != offset else (tz or offset)
    return ToolResult(True, f'Current local time: {formatted} ({tz_part})')


def list_directory(relative_path: str = '') -> ToolResult:
    """
    Lists the files and sub-folders inside a vault directory.

    Pass an empty string or omit to list the vault root.
    Folder entries include a note count, which helps decide where to place a new note.
    Use this to orient when the vault layout is unknown; prefer read_note or
    search_notes when you already have a path or keyword.
    """
    target = resolve_in_vault(relative_path)
    if target is None:
        return ToolResult(False, 'Access denied: path escapes the vault boundary.')
    if not target.exists():
        return ToolResult(False, f"Directory '{relative_path}' does not exist.")
    if not target.is_dir():
        return ToolResult(False, f"'{relative_path}' is a file. Use read_note instead.")

    subfolder_counts = _catalog().count_notes_by_subfolder(target)
    folders: list[str] = []
    notes: list[str] = []
    images: list[str] = []
    others: list[str] = []
    allowed_images = _image_suffixes()
    for item in sorted(target.iterdir()):
        if item.name.startswith('.'):
            continue
        if item.is_dir():
            note_count = subfolder_counts.get(item.name, 0)
            folders.append(f'📁 {item.name}/  ({note_count} note(s))')
        elif item.suffix.lower() == '.md':
            notes.append(f'📄 {item.name}')
        elif item.suffix.lower() in allowed_images:
            images.append(f'🖼 {item.name}')
        else:
            others.append(f'📎 {item.name}')

    label = relative_path or '(Vault Root)'
    lines = [f'Contents of /{label}:']
    lines.extend(folders)
    lines.extend(notes)
    if images:
        lines.append('Images (vault-relative path: folder above + filename → read_image):')
        lines.extend(images)
    lines.extend(others)
    if not folders and not notes and not images and not others:
        lines.append('  Directory is empty.')
    return ToolResult(True, '\n'.join(lines))


def create_folder(relative_path: str) -> ToolResult:
    """
    Creates a folder inside the vault (intermediate parents are created if needed).

    Call this before ``create_note`` or ``move_note`` when the destination folder
    does not yet exist; notes are never placed into folders that were not created
    explicitly.
    """
    raw = _normalize_folder_path(relative_path)
    if not raw:
        return ToolResult(
            False,
            'The vault root already exists; pass a subfolder path.',
        )
    path = _resolve_folder_path(relative_path)
    if path is None:
        return ToolResult(False, 'Access denied: path escapes the vault boundary.')
    if path.exists():
        if path.is_dir():
            return ToolResult(False, f"Folder '{relative_path}' already exists.")
        return ToolResult(
            False,
            f"'{relative_path}' already exists as a file. Choose a different path.",
        )
    try:
        path.mkdir(parents=True, exist_ok=False)
        rel = path.relative_to(_vault()).as_posix()
        return ToolResult(True, f"Created folder '{rel}/'.")
    except OSError as exc:
        return ToolResult(False, f'Could not create folder. {exc}')


def delete_folder(relative_path: str, confirm: bool = False) -> ToolResult:
    """
    Deletes an empty folder inside the vault.

    ``confirm`` **must** be ``True``; obtain explicit user confirmation first.
    The folder must contain no files or subfolders (including hidden dotfiles).
    Move or delete contents before removing the folder.
    """
    if not confirm:
        return ToolResult(
            False,
            f"Deletion of folder '{relative_path}' requires explicit user "
            'confirmation. Ask the user to confirm, then call delete_folder with '
            'confirm=true.',
        )
    raw = _normalize_folder_path(relative_path)
    if not raw:
        return ToolResult(False, 'Cannot delete the vault root.')
    path = _resolve_folder_path(relative_path)
    if path is None:
        return ToolResult(False, 'Access denied: path escapes the vault boundary.')
    if not path.exists():
        return ToolResult(False, f"Folder '{relative_path}' does not exist.")
    if not path.is_dir():
        return ToolResult(False, f"'{relative_path}' is not a folder.")
    entries = sorted(item.name for item in path.iterdir())
    if entries:
        visible = [name for name in entries if not name.startswith('.')]
        if visible:
            return ToolResult(
                False,
                f"Folder '{relative_path}' is not empty. Move or delete its contents first.",
            )
        hidden_list = ', '.join(entries)
        return ToolResult(
            False,
            f"Folder '{relative_path}' still contains hidden item(s): {hidden_list}.",
        )
    try:
        path.rmdir()
        rel = path.relative_to(_vault()).as_posix()
        return ToolResult(True, f"Deleted folder '{rel}/'.")
    except OSError as exc:
        return ToolResult(False, f'Could not delete folder. {exc}')


def _resolve_readable_text_fallback(note_ref: str) -> tuple[Optional[Path], Optional[ToolResult]]:
    """
    Fall back to reading an existing non-hidden plain-text file inside the vault
    (e.g. ``.json``, ``.txt``, ``.canvas``, ``.toml``) when ``read_note`` is
    called on a non-``.md`` file shown by ``list_directory``.
    """
    raw = note_ref.strip().replace('\\', '/').lstrip('/')
    if not raw or reject_parent_segments(raw):
        return None, None
    candidate = resolve_in_vault(raw)
    if candidate is None or not candidate.is_file():
        return None, None
    rel = candidate.relative_to(_vault())
    if is_hidden_vault_path(rel):
        return None, ToolResult(False, f"Access denied: '{note_ref}' is a hidden file.")
    if candidate.suffix.lower() in _image_suffixes():
        return None, ToolResult(
            False,
            f"'{note_ref}' is an image file. Use read_image(relative_path='{rel.as_posix()}') instead.",
        )
    try:
        with candidate.open('rb') as handle:
            for chunk in iter(lambda: handle.read(65536), b''):
                if b'\x00' in chunk:
                    return None, ToolResult(
                        False,
                        f"'{note_ref}' is a binary file and cannot be read as text.",
                    )
    except OSError as exc:
        return None, ToolResult(False, f'Could not read file. {exc}')
    return candidate, None


def read_note(note_title: str, start_line: int = 1, max_lines: int = 0) -> ToolResult:
    """
    Reads a note (or plain-text vault file) by bare title or vault-relative path.

    Use ``start_line`` (1-based) and ``max_lines`` to read a window of a long note;
    ``max_lines=0`` returns the entire file. The result appends an outgoing-links
    list at the end so you can see which other notes this one references.
    """
    path, err = _resolve_note_or_error(note_title)
    if err is not None or path is None:
        fallback_path, fallback_err = _resolve_readable_text_fallback(note_title)
        if fallback_err is not None:
            return fallback_err
        if fallback_path is not None:
            path = fallback_path
        else:
            return err or ToolResult(False, f"Note '{note_title}' not found.")
    try:
        content = _read_vault_text(path)
        links = _extract_wikilinks(content)
        lines = content.splitlines()
        total = len(lines)
        slice_footer = ''
        if total == 0:
            body = ''
        else:
            if start_line > total:
                return ToolResult(
                    False,
                    f"start_line ({start_line}) exceeds note length ({total} lines) "
                    f"for '{note_title}'.",
                )
            effective_start = max(1, start_line)
            if max_lines <= 0:
                body_lines = lines[effective_start - 1:]
            else:
                body_lines = lines[effective_start - 1:effective_start - 1 + max_lines]
            body = '\n'.join(body_lines)
            if max_lines > 0:
                end_line = effective_start - 1 + len(body_lines)
                if end_line < total:
                    slice_footer = (
                        f'\n\n…[lines {effective_start}–{end_line} of {total}; '
                        f'use start_line={end_line + 1} to continue]'
                    )
        link_suffix = f'\n\n---\n[Outgoing links: {", ".join(links)}]' if links else ''
        return ToolResult(True, body + slice_footer + link_suffix)
    except OSError as exc:
        return ToolResult(False, f'Could not read note. {exc}')


def create_note(note_title: str, content: str, folder: str = '') -> ToolResult:
    """
    Creates a new markdown note (optionally under ``folder``).

    The destination folder must already exist — use ``create_folder`` first.
    If *content* includes Markdown links whose target is a vault path, encode
    spaces and reserved characters in the URL portion so editors do not truncate
    the link at the first space; filesystem paths are unchanged.
    """
    filename = _ensure_md(note_title)
    vault = _vault()
    dest_dir, folder_err = _require_existing_folder(folder)
    if folder_err:
        return folder_err
    assert dest_dir is not None
    path = dest_dir / filename
    try:
        assert_in_vault(path)
    except ValueError as exc:
        return ToolResult(False, f'{exc}')
    if path.exists():
        return ToolResult(False, f"'{note_title}' already exists. Use edit_note to modify it.")
    try:
        atomic_write_text(path, content, encoding=_encoding())
        _catalog().on_note_changed(path, path_changed=True)
        return ToolResult(True, f"Created '{path.relative_to(vault)}'.")
    except OSError as exc:
        return ToolResult(False, f'Could not create note. {exc}')


def edit_note(note_title: str, content: str, mode: str = 'append') -> ToolResult:
    """
    Edits an existing note.

    ``mode`` options:
    - ``append``    — add *content* after the existing body (default; safest).
    - ``prepend``   — insert *content* before the body, after any YAML frontmatter.
    - ``overwrite`` — replace the entire file; use only when a full rewrite is needed.

    For targeted changes inside an existing note, prefer ``patch_note``.
    """
    path, err = _resolve_note_or_error(note_title)
    if err is not None or path is None:
        return err or ToolResult(False, f"Note '{note_title}' not found.")
    encoding = _encoding()
    try:
        if mode == 'overwrite':
            atomic_write_text(path, content, encoding=encoding)
        elif mode == 'append':
            existing = _read_vault_text(path)
            updated = (
                f'{existing.rstrip()}\n\n{content}'
                if existing.strip()
                else content
            )
            atomic_write_text(path, updated, encoding=encoding)
        elif mode == 'prepend':
            existing = _read_vault_text(path)
            meta, body = parse_frontmatter(existing)
            new_body = f'{content}\n\n{body}' if body.strip() else content
            updated = serialize_frontmatter(meta, new_body) if meta else new_body
            atomic_write_text(path, updated, encoding=encoding)
        else:
            return ToolResult(
                False,
                f"Unknown mode '{mode}'. Valid options: 'append', 'prepend', 'overwrite'.",
            )
        _catalog().on_note_changed(path)
        return ToolResult(True, f"Note '{note_title}' updated ({mode} mode).")
    except OSError as exc:
        return ToolResult(False, f'Could not edit note. {exc}')


def patch_note(note_title: str, old_text: str, new_text: str) -> ToolResult:
    """
    Replace one exact passage in an existing note without rewriting the whole file.

    ``old_text`` must match exactly once in the note; if it matches zero times
    or multiple times, include more surrounding context and retry.
    """
    if not old_text:
        return ToolResult(False, 'old_text must be a non-empty string.')
    path, err = _resolve_note_or_error(note_title)
    if err is not None or path is None:
        return err or ToolResult(False, f"Note '{note_title}' not found.")
    encoding = _encoding()
    try:
        existing = _read_vault_text(path)
        occurrences = existing.count(old_text)
        if occurrences == 0:
            return ToolResult(
                False,
                f"Text to replace was not found in '{note_title}'. "
                'Read the note first and copy the exact passage.',
            )
        if occurrences > 1:
            return ToolResult(
                False,
                f"Text to replace matched {occurrences} times in '{note_title}'. "
                'Include more surrounding lines so the match is unique.',
            )
        updated = existing.replace(old_text, new_text, 1)
        atomic_write_text(path, updated, encoding=encoding)
        _catalog().on_note_changed(path)
        return ToolResult(True, f"Patched '{note_title}' (1 replacement).")
    except OSError as exc:
        return ToolResult(False, f'Could not patch note. {exc}')


def move_note(note_title: str, destination_folder: str) -> ToolResult:
    """
    Moves a note to another folder inside the vault.

    The destination folder must already exist — use ``create_folder`` first.
    """
    path, err = _resolve_note_or_error(note_title)
    if err is not None or path is None:
        return err or ToolResult(False, f"Note '{note_title}' not found.")
    vault = _vault()
    dest_dir, folder_err = _require_existing_folder(destination_folder)
    if folder_err:
        return folder_err
    assert dest_dir is not None
    dest_path = dest_dir / path.name
    try:
        assert_in_vault(dest_path)
    except ValueError as exc:
        return ToolResult(False, f'{exc}')
    if dest_path.exists():
        return ToolResult(
            False,
            f"'{path.name}' already exists in '{destination_folder}'. "
            'Rename or remove it first.',
        )
    try:
        path.rename(dest_path)
        _catalog().on_note_changed(
            dest_path,
            path_changed=True,
            former_path=path,
        )
        return ToolResult(True, f"Moved '{note_title}' → '{dest_path.relative_to(vault)}'.")
    except OSError as exc:
        return ToolResult(False, f'Could not move note. {exc}')


def delete_note(note_title: str, confirm: bool = False) -> ToolResult:
    """
    Deletes a note permanently.

    ``confirm`` **must** be ``True``; the agent must obtain explicit user
    confirmation before passing this flag. Calling with the default
    ``confirm=False`` is intentionally a no-op error so that accidental or
    un-confirmed deletions are impossible.
    """
    if not confirm:
        return ToolResult(
            False,
            f"Deletion of '{note_title}' requires explicit user "
            'confirmation. Ask the user to confirm, then call delete_note with '
            'confirm=true.',
        )
    path, err = _resolve_note_or_error(note_title)
    if err is not None or path is None:
        return err or ToolResult(False, f"Note '{note_title}' not found.")
    try:
        path.unlink()
        _catalog().on_note_changed(path, deleted=True)
        return ToolResult(True, f"Deleted '{note_title}'.")
    except OSError as exc:
        return ToolResult(False, f'Could not delete note. {exc}')


def search_notes(query: str, case_sensitive: bool = False) -> ToolResult:
    """
    Full-text search across all markdown notes, including filename stems.

    Returns every matching filename and line from the indexed vault catalog.
    Prefer this over manually browsing with list_directory when looking for
    notes by topic, keyword, or title fragment.
    """
    hits = _catalog().search_text(query, case_sensitive=case_sensitive)
    if not hits:
        return ToolResult(True, f"No notes found containing '{query}'.")
    results: list[str] = []
    for hit in hits:
        if hit.kind == 'filename':
            results.append(f'  [{hit.rel_path}]  ← filename match')
        else:
            results.append(
                f'  [{hit.rel_path}] line {hit.line_number}: {hit.line_text}',
            )
    return ToolResult(
        True,
        f"Search for '{query}' ({len(results)} match(es)):\n" + '\n'.join(results),
    )


def get_backlinks(note_title: str) -> ToolResult:
    """
    Find all notes that [[wikilink]] to the given note title.

    Uses the indexed vault catalog and matches aliases, heading anchors, and
    folder-qualified links.
    """
    target = note_title.removesuffix('.md')
    backlinks = [f'  📄 {rel}' for rel in _catalog().backlinks(target)]
    if not backlinks:
        return ToolResult(True, f"No backlinks found for '[[{target}]]'.")
    return ToolResult(
        True,
        f"Notes linking to '[[{target}]]' ({len(backlinks)}):\n" + '\n'.join(backlinks),
    )


def update_frontmatter(note_title: str, metadata: dict[str, Any]) -> ToolResult:
    """
    Merge keys into a note's YAML frontmatter, creating it if absent.

    Common keys: ``tags`` (list of strings), ``date``, ``aliases`` (list),
    ``title``. Existing keys not in *metadata* are preserved.
    """
    if not YAML_AVAILABLE:
        return ToolResult(False, 'PyYAML is not installed. Run: pip install PyYAML')
    path, err = _resolve_note_or_error(note_title)
    if err is not None or path is None:
        return err or ToolResult(False, f"Note '{note_title}' not found.")
    encoding = _encoding()
    try:
        content = _read_vault_text(path)
        existing_meta, body = parse_frontmatter(content)
        existing_meta.update(metadata)
        atomic_write_text(path, serialize_frontmatter(existing_meta, body), encoding=encoding)
        _catalog().on_note_changed(path)
        return ToolResult(True, f"Frontmatter updated on '{note_title}'.")
    except OSError as exc:
        return ToolResult(False, f'Could not update frontmatter. {exc}')


def read_image(relative_path: str, mode: str = 'full') -> ToolResult:
    """OCR or describe an image inside the vault via the vision model."""
    ctx = get_context()
    vault = _vault()
    limits = ctx.defaults.limits
    raw = relative_path.strip().replace('\\', '/').lstrip('/')
    path = resolve_in_vault(raw)
    if path is None:
        return ToolResult(False, 'Access denied: path escapes the vault boundary.')
    if not path.is_file():
        return ToolResult(False, f"Not a file: '{relative_path}'")
    suffix = path.suffix.lower()
    allowed = _image_suffixes()
    if suffix not in allowed:
        return ToolResult(
            False,
            f'Unsupported image type {suffix!r}. '
            f'Supported: {", ".join(sorted(allowed))}',
        )
    try:
        image_bytes = path.read_bytes()
    except OSError as exc:
        return ToolResult(False, f'Could not read image. {exc}')
    if len(image_bytes) > limits.image_max_bytes:
        return ToolResult(
            False,
            f'Image too large ({len(image_bytes)} bytes). '
            f'Maximum is {limits.image_max_bytes} bytes.',
        )
    prompt = _vision_prompt(mode)
    if prompt is None:
        valid = ', '.join(sorted(_VISION_MODE_NAMES))
        return ToolResult(False, f"Unknown mode '{mode}'. Valid: {valid}.")
    encoded_image = base64.b64encode(image_bytes).decode('ascii')
    vision_model = active_vision_model()
    timeout_seconds = float(limits.vision_timeout_seconds)
    try:
        response = call_with_timeout(
            lambda: ctx.ollama_client.chat(
                model=vision_model,
                messages=[{'role': 'user', 'content': prompt, 'images': [encoded_image]}],
                stream=False,
            ),
            timeout_seconds,
        )
    except TimeoutError:
        return ToolResult(
            False,
            f'Vision request timed out after {limits.vision_timeout_seconds}s. '
            'Try a smaller image or different model.',
        )
    except Exception as exc:
        return ToolResult(
            False,
            f'Vision request failed ({vision_model}). {exc}. '
            'Ensure the model supports images or set --vision-model / '
            'OLLAMA_VISION_MODEL.',
        )
    raw_msg = (
        response.get('message')
        if isinstance(response, dict)
        else getattr(response, 'message', None)
    )
    msg = msg_to_dict(raw_msg or {})
    text = (msg.get('content') or '').strip()
    if not text:
        return ToolResult(False, 'Vision model returned empty content.')
    rel = path.relative_to(vault)
    return ToolResult(True, f'[Image: {rel} | model={vision_model} | mode={mode}]\n\n{text}')


def rename_note(note_title: str, new_title: str) -> ToolResult:
    """
    Rename a note in place (same folder, new filename).

    Automatically updates all [[wikilinks]] pointing to the old title across
    the vault (preserving folder prefix, #heading anchors, and |aliases).
    Use move_note instead if you want to change the folder.
    """
    path, err = _resolve_note_or_error(note_title)
    if err is not None or path is None:
        return err or ToolResult(False, f"Note '{note_title}' not found.")
    dest = path.parent / _ensure_md(new_title)
    try:
        assert_in_vault(dest)
    except ValueError as exc:
        return ToolResult(False, f'{exc}')
    if dest.exists():
        return ToolResult(False, f"'{new_title}' already exists in the same folder.")
    old_stem = path.stem
    try:
        former = path
        path.rename(dest)
        _catalog().on_note_changed(dest, path_changed=True, former_path=former)
    except OSError as exc:
        return ToolResult(False, f'Could not rename note. {exc}')
    updated_count = _update_wikilinks(old_stem, dest.stem)
    suffix = f' Updated [[links]] in {updated_count} other note(s).' if updated_count else ''
    return ToolResult(True, f"Renamed '{note_title}' → '{dest.name}'.{suffix}")


def search_by_tag(tag: str) -> ToolResult:
    """
    Find all notes matching *tag* in YAML frontmatter or inline ``#tags``.

    Matching is case-insensitive, ignores leading ``#``, and supports nested
    tags (searching ``flashcards`` matches ``#flashcards/subdeck``).
    """
    matches = [f'  📄 {rel}' for rel in _catalog().search_tag(tag)]
    if not matches:
        return ToolResult(True, f"No notes found with tag '{tag}'.")
    return ToolResult(
        True,
        f"Notes tagged '{tag}' ({len(matches)}):\n" + '\n'.join(matches),
    )


def _update_wikilinks(old_stem: str, new_stem: str) -> int:
    """Replace ``[[old_stem...]]`` with ``[[new_stem...]]`` across all notes."""
    if old_stem == new_stem:
        return 0
    pattern = re.compile(
        r'\[\[([^\]|#\n]+/)?'
        + re.escape(old_stem)
        + r'(#[^\]|\n]*)?(\|[^\]]*)?\]\]',
        re.IGNORECASE,
    )
    encoding = _encoding()
    updated_paths: list[Path] = []
    for note_path in iter_vault_notes():
        try:
            content = _read_vault_text(note_path)
        except OSError:
            continue
        new_content = pattern.sub(
            lambda m: f'[[{m.group(1) or ""}{new_stem}{m.group(2) or ""}{m.group(3) or ""}]]',
            content,
        )
        if new_content != content:
            try:
                atomic_write_text(note_path, new_content, encoding=encoding)
                updated_paths.append(note_path)
            except OSError as exc:
                logger.warning('Could not write wikilink update to %s: %s', note_path, exc)
    if updated_paths:
        _catalog().on_notes_changed(updated_paths)
    return len(updated_paths)


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

# Tools whose ``content`` argument may be huge — terminal log preview truncates these.
CONTENT_HEAVY_TOOLS: Final[frozenset[str]] = frozenset({'create_note', 'edit_note'})

TOOL_MAP: dict[str, Callable[..., ToolResult]] = {
    'get_current_time': get_current_time,
    'list_directory': list_directory,
    'create_folder': create_folder,
    'delete_folder': delete_folder,
    'read_note': read_note,
    'create_note': create_note,
    'edit_note': edit_note,
    'patch_note': patch_note,
    'move_note': move_note,
    'rename_note': rename_note,
    'delete_note': delete_note,
    'search_notes': search_notes,
    'search_by_tag': search_by_tag,
    'get_backlinks': get_backlinks,
    'update_frontmatter': update_frontmatter,
    'read_image': read_image,
}

TOOL_LIST: list[Callable[..., ToolResult]] = list(TOOL_MAP.values())
