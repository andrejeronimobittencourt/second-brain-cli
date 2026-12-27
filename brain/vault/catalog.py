"""Unified vault catalog: path index + SQLite full-text search index."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from brain.core.context import get_context
from brain.vault.frontmatter import extract_note_tags, normalize_tag
from brain.vault.notes import iter_vault_notes
from brain.vault.paths import assert_in_vault, is_hidden_vault_path, vault_root

logger = logging.getLogger(__name__)

# FTS5: Full-Text Search 5 — SQLite extension for fast indexed text search.
INDEX_SCHEMA_VERSION = 1
FALLBACK_INDEX_FILENAME = '.agent_search_index.sqlite3'


@dataclass
class NoteRecord:
    """Cached note content keyed by vault-relative POSIX path."""

    rel_path: str
    mtime_ns: int
    text: str


@dataclass(frozen=True)
class SearchHit:
    """One full-text search match."""

    rel_path: str
    kind: Literal['filename', 'line']
    line_number: int = 0
    line_text: str = ''


def cache_db_path(vault: Path) -> Path:
    """
    Return the SQLite cache database path for *vault*.

    Uses ``$XDG_CACHE_HOME/second-brain/<hash>.sqlite3`` (default
    ``~/.cache/second-brain/``) so the user's vault stays clean. Falls back to
    a dotfile inside the vault only if the OS cache directory is unwritable.
    """
    resolved = Path(os.path.realpath(vault))
    vault_hash = hashlib.sha256(resolved.as_posix().encode('utf-8')).hexdigest()[:16]
    xdg_cache = os.environ.get('XDG_CACHE_HOME', '').strip()
    cache_root = (
        Path(xdg_cache).expanduser()
        if xdg_cache
        else Path.home() / '.cache'
    )
    preferred_dir = cache_root / 'second-brain'
    try:
        preferred_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(preferred_dir, 0o700)
        except OSError:
            pass
        return preferred_dir / f'{vault_hash}.sqlite3'
    except OSError:
        return resolved / FALLBACK_INDEX_FILENAME


def _build_wikilink_pattern(note_title: str) -> re.Pattern[str]:
    """
    Match wikilinks targeting *note_title*, including optional folder prefix,
    heading anchors (``#Section``), and display aliases (``|Alias``).
    """
    target = note_title.removesuffix('.md')
    return re.compile(
        r'\[\[(?:[^\]|#\n]+/)?'
        + re.escape(target)
        + r'(?:#[^\]|\n]*)?(?:\|[^\]]*)?\]\]',
        re.IGNORECASE,
    )


class VaultCatalog:
    """
    Per-process vault catalog: case-insensitive filename lookup and
    SQLite-backed full-text, backlink, and tag index.
    """

    def __init__(self) -> None:
        self._notes: dict[str, NoteRecord] = {}
        self._text_loaded: bool = False
        self._path_index: dict[str, list[Path]] = {}
        self._path_index_valid: bool = False
        self._indexed_root: Path | None = None
        self._conn: sqlite3.Connection | None = None
        self._fts_enabled: bool = False
        self._lock = threading.Lock()

    def _reset_if_vault_changed_unlocked(self) -> Path:
        root = vault_root()
        if self._indexed_root != root:
            self._close_db_unlocked()
            self._notes.clear()
            self._text_loaded = False
            self._path_index.clear()
            self._path_index_valid = False
            self._indexed_root = root
        return root

    def _close_db_unlocked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None
            self._fts_enabled = False

    def _open_db_unlocked(self, root: Path) -> sqlite3.Connection | None:
        if self._conn is not None:
            return self._conn
        db_path = cache_db_path(root)
        try:
            conn = sqlite3.connect(str(db_path), check_same_thread=False)
            try:
                os.chmod(db_path, 0o600)
            except OSError:
                pass
        except sqlite3.Error as exc:
            logger.warning('Could not open search index DB at %s: %s', db_path, exc)
            return None
        try:
            conn.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)')
            row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if row is not None and row[0] != str(INDEX_SCHEMA_VERSION):
                conn.execute('DROP TABLE IF EXISTS notes')
                conn.execute('DROP TABLE IF EXISTS notes_fts')
            conn.execute(
                'CREATE TABLE IF NOT EXISTS notes ('
                '  rel_path TEXT PRIMARY KEY,'
                '  mtime_ns INTEGER NOT NULL,'
                '  text TEXT NOT NULL'
                ')',
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(INDEX_SCHEMA_VERSION),),
            )
            try:
                conn.execute(
                    'CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts '
                    'USING fts5(rel_path, text)',
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            conn.commit()
            self._conn = conn
            return conn
        except sqlite3.Error as exc:
            logger.warning('Search index schema initialization failed: %s', exc)
            try:
                conn.close()
            except sqlite3.Error:
                pass
            return None

    def _upsert_db_rows_unlocked(
        self,
        conn: sqlite3.Connection,
        records: Iterable[NoteRecord],
    ) -> None:
        record_list = list(records)
        if not record_list:
            return
        conn.executemany(
            'INSERT OR REPLACE INTO notes (rel_path, mtime_ns, text) VALUES (?, ?, ?)',
            [(r.rel_path, r.mtime_ns, r.text) for r in record_list],
        )
        if self._fts_enabled:
            conn.executemany(
                'DELETE FROM notes_fts WHERE rel_path = ?',
                [(r.rel_path,) for r in record_list],
            )
            conn.executemany(
                'INSERT INTO notes_fts (rel_path, text) VALUES (?, ?)',
                [(r.rel_path, r.text) for r in record_list],
            )

    def _delete_db_rows_unlocked(
        self,
        conn: sqlite3.Connection,
        rel_paths: Iterable[str],
    ) -> None:
        path_list = list(rel_paths)
        if not path_list:
            return
        conn.executemany(
            'DELETE FROM notes WHERE rel_path = ?',
            [(rel,) for rel in path_list],
        )
        if self._fts_enabled:
            conn.executemany(
                'DELETE FROM notes_fts WHERE rel_path = ?',
                [(rel,) for rel in path_list],
            )

    def _encoding(self) -> str:
        return get_context().user.note_encoding or 'utf-8'

    # ------------------------------------------------------------------
    # Path index (lazy rebuild; skipped on content-only edits)
    # ------------------------------------------------------------------

    def _rebuild_path_index_unlocked(self) -> None:
        self._path_index = {}
        for note_path in iter_vault_notes():
            self._path_index.setdefault(note_path.name.lower(), []).append(note_path)
        self._path_index_valid = True

    def _ensure_path_index_unlocked(self) -> Path:
        root = self._reset_if_vault_changed_unlocked()
        if not self._path_index_valid:
            self._rebuild_path_index_unlocked()
        return root

    def find_all_by_title(self, title: str) -> list[Path]:
        """Return all notes matching *title* (case-insensitive filename), sorted."""
        filename = title if title.lower().endswith('.md') else f'{title}.md'
        with self._lock:
            self._ensure_path_index_unlocked()
            paths = list(self._path_index.get(filename.lower(), []))
        return sorted(paths)

    def find_by_title(self, title: str) -> Path | None:
        """Return the first note matching *title* (case-insensitive filename)."""
        paths = self.find_all_by_title(title)
        return paths[0] if paths else None

    def count_notes_by_subfolder(self, folder: Path) -> dict[str, int]:
        """
        Count indexed ``.md`` notes under each immediate child folder of *folder*
        in a single pass over the path index.
        """
        counts: dict[str, int] = {}
        with self._lock:
            root = self._ensure_path_index_unlocked()
            for paths in self._path_index.values():
                for note_path in paths:
                    try:
                        rel_to_vault = note_path.relative_to(root)
                    except ValueError:
                        continue
                    if is_hidden_vault_path(rel_to_vault):
                        continue
                    try:
                        rel_to_folder = note_path.relative_to(folder)
                    except ValueError:
                        continue
                    if len(rel_to_folder.parts) >= 2:
                        top_child = rel_to_folder.parts[0]
                        counts[top_child] = counts.get(top_child, 0) + 1
        return counts

    def count_notes_under(self, folder: Path) -> int:
        """Count indexed ``.md`` notes under *folder* (non-hidden)."""
        count = 0
        with self._lock:
            root = self._ensure_path_index_unlocked()
            for paths in self._path_index.values():
                for note_path in paths:
                    try:
                        note_path.relative_to(folder)
                        rel_to_vault = note_path.relative_to(root)
                    except ValueError:
                        continue
                    if not is_hidden_vault_path(rel_to_vault):
                        count += 1
        return count

    def invalidate(self) -> None:
        """Force full reload of path and text indexes on next access."""
        with self._lock:
            self._close_db_unlocked()
            self._path_index_valid = False
            self._path_index.clear()
            self._text_loaded = False
            self._notes.clear()
            self._indexed_root = None

    # ------------------------------------------------------------------
    # Persistent text index reconciliation
    # ------------------------------------------------------------------

    def _ensure_text_loaded(self) -> None:
        with self._lock:
            root = self._reset_if_vault_changed_unlocked()
            if self._text_loaded:
                return
            conn = self._open_db_unlocked(root)
            if conn is not None:
                try:
                    for rel_path, mtime_ns, text in conn.execute(
                        'SELECT rel_path, mtime_ns, text FROM notes',
                    ):
                        self._notes[rel_path] = NoteRecord(
                            rel_path=rel_path,
                            mtime_ns=int(mtime_ns),
                            text=str(text),
                        )
                except sqlite3.Error as exc:
                    logger.warning('Failed reading search index rows: %s', exc)
                    self._notes.clear()

            encoding = self._encoding()
            seen: set[str] = set()
            upserts: list[NoteRecord] = []
            for abs_path in iter_vault_notes():
                try:
                    rel_str = abs_path.relative_to(root).as_posix()
                    mtime_ns = abs_path.stat().st_mtime_ns
                except (ValueError, OSError):
                    continue
                seen.add(rel_str)
                existing = self._notes.get(rel_str)
                if existing is None or existing.mtime_ns != mtime_ns:
                    try:
                        text = abs_path.read_text(encoding=encoding, errors='replace')
                    except OSError:
                        continue
                    record = NoteRecord(rel_path=rel_str, mtime_ns=mtime_ns, text=text)
                    self._notes[rel_str] = record
                    upserts.append(record)

            stale = [rel for rel in self._notes if rel not in seen]
            for rel in stale:
                del self._notes[rel]

            if conn is not None and (upserts or stale):
                try:
                    with conn:
                        self._upsert_db_rows_unlocked(conn, upserts)
                        self._delete_db_rows_unlocked(conn, stale)
                except sqlite3.Error as exc:
                    logger.warning('Failed updating search index DB: %s', exc)

            self._text_loaded = True

    def _rel_key(self, abs_path: Path, root: Path) -> str | None:
        try:
            rel = abs_path.relative_to(root)
        except ValueError:
            return None
        if is_hidden_vault_path(rel):
            return None
        return rel.as_posix()

    def _read_record_unlocked(self, abs_path: Path, rel_str: str) -> NoteRecord | None:
        try:
            real = assert_in_vault(abs_path)
            mtime_ns = real.stat().st_mtime_ns
            text = real.read_text(encoding=self._encoding(), errors='replace')
            return NoteRecord(rel_path=rel_str, mtime_ns=mtime_ns, text=text)
        except (ValueError, OSError):
            return None

    def on_notes_changed(
        self,
        paths: Iterable[Path],
        *,
        path_changed: bool = False,
        deleted_paths: Iterable[Path] = (),
    ) -> None:
        """
        Refresh indexes for multiple notes in a single SQLite transaction.

        Never sets ``_text_loaded = True`` before a full load has happened, so
        editing a note before the first search cannot wipe the rest of the index.
        """
        with self._lock:
            root = self._reset_if_vault_changed_unlocked()
            if path_changed or deleted_paths:
                self._path_index_valid = False

            to_delete: list[str] = []
            for del_path in deleted_paths:
                rel_str = self._rel_key(del_path, root)
                if rel_str is None:
                    continue
                to_delete.append(rel_str)
                self._notes.pop(rel_str, None)

            upserts: list[NoteRecord] = []
            for note_path in paths:
                if not note_path.is_file():
                    continue
                rel_str = self._rel_key(note_path, root)
                if rel_str is None:
                    continue
                record = self._read_record_unlocked(note_path, rel_str)
                if record is not None:
                    self._notes[rel_str] = record
                    upserts.append(record)

            if upserts or to_delete:
                conn = self._open_db_unlocked(root)
                if conn is not None:
                    try:
                        with conn:
                            self._delete_db_rows_unlocked(conn, to_delete)
                            self._upsert_db_rows_unlocked(conn, upserts)
                    except sqlite3.Error as exc:
                        logger.warning('Failed persisting catalog update: %s', exc)

    def on_note_changed(
        self,
        path: Path,
        *,
        path_changed: bool = False,
        deleted: bool = False,
        former_path: Path | None = None,
    ) -> None:
        """Refresh indexes after a single vault mutation."""
        deleted_list: list[Path] = []
        if former_path is not None:
            deleted_list.append(former_path)
        if deleted:
            deleted_list.append(path)
            self.on_notes_changed((), path_changed=True, deleted_paths=deleted_list)
            return
        self.on_notes_changed(
            (path,) if path.is_file() else (),
            path_changed=path_changed,
            deleted_paths=deleted_list,
        )

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def search_text(
        self,
        query: str,
        *,
        case_sensitive: bool = False,
    ) -> list[SearchHit]:
        """Full-text search across filename stems and note bodies."""
        self._ensure_text_loaded()
        flags = 0 if case_sensitive else re.IGNORECASE
        pattern = re.compile(re.escape(query), flags)
        hits: list[SearchHit] = []
        with self._lock:
            records = sorted(self._notes.values(), key=lambda record: record.rel_path)
        for record in records:
            rel_path = Path(record.rel_path)
            if pattern.search(rel_path.stem):
                hits.append(SearchHit(rel_path=record.rel_path, kind='filename'))
            for line_number, line in enumerate(record.text.splitlines(), 1):
                if pattern.search(line):
                    hits.append(
                        SearchHit(
                            rel_path=record.rel_path,
                            kind='line',
                            line_number=line_number,
                            line_text=line.strip(),
                        ),
                    )
        return hits

    def backlinks(self, note_title: str) -> list[str]:
        """Return vault-relative paths of notes that wikilink to *note_title*."""
        pattern = _build_wikilink_pattern(note_title)
        self._ensure_text_loaded()
        with self._lock:
            records = sorted(self._notes.values(), key=lambda record: record.rel_path)
        return [record.rel_path for record in records if pattern.search(record.text)]

    def search_tag(self, tag: str) -> list[str]:
        """
        Return vault-relative paths matching *tag* in YAML frontmatter or inline
        ``#tags`` (case-insensitive, supports nested ``#parent/child`` tags).
        """
        target = normalize_tag(tag)
        if not target:
            return []
        prefix = f'{target}/'
        self._ensure_text_loaded()
        with self._lock:
            records = sorted(self._notes.values(), key=lambda record: record.rel_path)
        matches: list[str] = []
        for record in records:
            note_tags = extract_note_tags(record.text)
            if any(item == target or item.startswith(prefix) for item in note_tags):
                matches.append(record.rel_path)
        return matches


_CATALOG = VaultCatalog()


def get_vault_catalog() -> VaultCatalog:
    """Return the process-wide vault catalog singleton."""
    return _CATALOG
