"""Prompt-toolkit output pane for the interactive REPL (Rich panels without cursor escapes)."""

from __future__ import annotations

import re
import textwrap
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from brain.core.context import get_context
from brain.core.sanitize import extract_display_thinking, sanitize_assistant_text
from brain.ui import format as ui_format

ANSI = None  # type: ignore[misc, assignment]

try:
    from prompt_toolkit.formatted_text import ANSI
except ImportError:
    pass

_RICH_TAG_RE = re.compile(r'\[/?[^\]]+\]')


def _strip_rich_tags(markup: str) -> str:
    """Best-effort plain text when Rich rendering is unavailable."""
    return _RICH_TAG_RE.sub('', markup)


@dataclass
class _SpinnerState:
    message: str
    frame: int = 0


def scroll_hint_line(*, direction: str, count: int) -> str:
    """Return one scroll hint row matching the transcript viewport style."""
    arrow = '↑' if direction == 'up' else '↓'
    return f'{arrow} {count} more ─────────────────'


def _wrap_prompt_paragraph(paragraph: str, width: int) -> list[str]:
    """Wrap one paragraph for the REPL transcript."""
    if not paragraph.strip():
        return ['']
    wrapped = textwrap.wrap(
        paragraph,
        width=max(8, width),
        break_long_words=True,
        break_on_hyphens=False,
    )
    return wrapped if wrapped else ['']


class ReplDisplaySink:
    """
    Session transcript for the REPL output pane.

    Completed turns accumulate in ``_history`` for the whole session. The active
    turn (user prompt, streaming panel, tool lines) layers on top until
    :meth:`commit_turn`. Transcript lines are cached and invalidated only when
    content changes.
    """

    def __init__(self, invalidate: Callable[[], None]) -> None:
        self._invalidate = invalidate
        self._lock = threading.Lock()
        self._history: list[str] = []
        self._turn_blocks: list[str] = []
        self._streaming = False
        self._stream_text = ''
        self._live_ansi = ''
        self._thinking_streaming = False
        self._thinking_text = ''
        self._thinking_raw = ''
        self._thinking_live_ansi = ''
        self._thinking_committed = False
        self._thinking_block_index: int | None = None
        self._spinner: _SpinnerState | None = None
        self._cached_lines: list[str] | None = None

    def _mark_dirty_unlocked(self) -> None:
        self._cached_lines = None

    def has_spinner(self) -> bool:
        with self._lock:
            return self._spinner is not None

    def has_committed_thinking(self) -> bool:
        with self._lock:
            return self._thinking_committed

    def has_live_answer(self) -> bool:
        """Return True while a streaming answer panel is visible but not committed."""
        with self._lock:
            return bool(self._live_ansi)

    def has_live_thinking(self) -> bool:
        with self._lock:
            return bool(self._thinking_live_ansi)

    def append_user_prompt(self, text: str) -> None:
        """Record the user's submitted line(s) in the active turn."""
        label = get_context().defaults.repl.prompt_label
        inner = ui_format.repl_transcript_inner_width()
        prefix = f'{label}: '
        continuation = '    '
        first_width = max(8, inner - len(prefix))
        cont_width = max(8, inner - len(continuation))

        markup_lines: list[str] = []
        plain_lines: list[str] = []
        seen_content = False
        for paragraph in text.split('\n'):
            wrap_width = first_width if not seen_content else cont_width
            for wrapped_line in _wrap_prompt_paragraph(paragraph, wrap_width):
                safe_line = ui_format.escape_rich_markup(wrapped_line)
                if not seen_content:
                    markup_lines.append(f'[bold]{ui_format.escape_rich_markup(prefix)}[/]{safe_line}')
                    plain_lines.append(f'{prefix}{wrapped_line}')
                    seen_content = True
                else:
                    markup_lines.append(f'{continuation}{safe_line}')
                    plain_lines.append(f'{continuation}{wrapped_line}')

        if not markup_lines:
            markup_lines.append(f'[bold]{ui_format.escape_rich_markup(prefix)}[/]')
            plain_lines.append(prefix)

        ansi = ui_format.render_markup_to_ansi('\n'.join(markup_lines))
        if not ansi:
            ansi = '\n'.join(plain_lines) + '\n'
        line = ansi if ansi.endswith('\n') else f'{ansi}\n'
        with self._lock:
            self._turn_blocks.append(line)
            self._mark_dirty_unlocked()
        self._invalidate()

    def append_session_rich(self, markup: str) -> None:
        """Append a Rich-markup block to permanent session history."""
        ansi = ui_format.render_markup_to_ansi(markup)
        if not ansi:
            plain = _strip_rich_tags(markup)
            ansi = f'{plain}\n' if plain.strip() else ''
        if not ansi:
            return
        line = ansi if ansi.endswith('\n') else f'{ansi}\n'
        with self._lock:
            self._history.append(line)
            self._mark_dirty_unlocked()
        self._invalidate()

    def append_session_raw(self, text: str) -> None:
        """Append raw text to permanent session history."""
        if not text:
            return
        line = text if text.endswith('\n') else f'{text}\n'
        with self._lock:
            self._history.append(line)
            self._mark_dirty_unlocked()
        self._invalidate()

    def start_spinner(self, message: str, spinner_name: str = '') -> None:
        _ = spinner_name
        with self._lock:
            self._spinner = _SpinnerState(message=message)
            self._mark_dirty_unlocked()
        self._invalidate()

    def stop_spinner(self) -> None:
        with self._lock:
            if self._spinner is None:
                return
            self._spinner = None
            self._mark_dirty_unlocked()
        self._invalidate()

    def tick_spinner(self) -> None:
        with self._lock:
            if self._spinner is None:
                return
            self._spinner.frame += 1
            self._mark_dirty_unlocked()

    def append_rich(self, markup: str) -> None:
        """Append one Rich-markup line/block to the active turn."""
        ansi = ui_format.render_markup_to_ansi(markup)
        if not ansi:
            plain = _strip_rich_tags(markup)
            ansi = f'{plain}\n' if plain.strip() else ''
        if not ansi:
            return
        line = ansi if ansi.endswith('\n') else f'{ansi}\n'
        with self._lock:
            self._turn_blocks.append(line)
            self._mark_dirty_unlocked()
        self._invalidate()

    def append_info_panel(self, content: str) -> None:
        """Append a dim status panel to the active turn."""
        ansi = ui_format.render_info_panel_to_ansi(content)
        if not ansi:
            return
        line = ansi if ansi.endswith('\n') else f'{ansi}\n'
        with self._lock:
            self._turn_blocks.append(line)
            self._mark_dirty_unlocked()
        self._invalidate()

    def append_raw(self, text: str) -> None:
        """Append raw text (for example from ``print()``) to the active turn."""
        if not text:
            return
        line = text if text.endswith('\n') else f'{text}\n'
        with self._lock:
            self._turn_blocks.append(line)
            self._mark_dirty_unlocked()
        self._invalidate()

    def begin_answer_stream(self) -> None:
        with self._lock:
            self._streaming = True
            self._stream_text = ''
            self._live_ansi = ''
            self._mark_dirty_unlocked()
        self._invalidate()

    def cancel_answer_stream(self) -> None:
        """Drop an in-flight answer stream without committing a panel."""
        with self._lock:
            self._streaming = False
            self._stream_text = ''
            self._live_ansi = ''
            self._mark_dirty_unlocked()
        self._invalidate()

    def update_answer_stream(self, content: str, *, markdown: bool = False) -> None:
        if not content.strip():
            return
        ansi = ui_format.render_answer_panel_to_ansi(content, markdown=markdown)
        if not ansi:
            ansi = ui_format.plain_answer_block(content)
        with self._lock:
            self._streaming = True
            self._stream_text = content
            self._live_ansi = ansi
            self._mark_dirty_unlocked()
        self._invalidate()

    def end_answer_stream(self, final_content: str | None = None) -> None:
        """Finalize the answer stream with Markdown rendering outside the lock."""
        with self._lock:
            text = final_content if final_content is not None else self._stream_text
            if not text.strip():
                self._streaming = False
                self._stream_text = ''
                self._live_ansi = ''
                self._mark_dirty_unlocked()
                should_render = False
            else:
                should_render = True

        if should_render:
            ansi = ui_format.render_answer_panel_to_ansi(text, markdown=True)
            block = ansi if ansi else ui_format.plain_answer_block(text)
            with self._lock:
                if block:
                    self._turn_blocks.append(block if block.endswith('\n') else f'{block}\n')
                self._streaming = False
                self._stream_text = ''
                self._live_ansi = ''
                self._mark_dirty_unlocked()
        self._invalidate()

    def _filtered_thinking_for_display(
        self,
        *,
        final_content: str | None,
        thinking_raw: str,
        thinking_text: str,
    ) -> str:
        """Return filtered display text; never raw scaffold."""
        ctx = get_context()
        for candidate in (final_content, thinking_raw, thinking_text):
            if candidate and candidate.strip():
                extracted = extract_display_thinking(candidate.strip(), streaming=False)
                if extracted:
                    return sanitize_assistant_text(extracted, ctx)
        return ''

    def _clear_thinking_live_unlocked(self) -> None:
        self._thinking_streaming = False
        self._thinking_text = ''
        self._thinking_raw = ''
        self._thinking_live_ansi = ''
        self._mark_dirty_unlocked()

    def revert_thinking_commit(self) -> None:
        """Remove a committed reasoning panel from the active turn (tool rounds)."""
        with self._lock:
            self._clear_thinking_live_unlocked()
            if not self._thinking_committed:
                return
            idx = self._thinking_block_index
            if idx is not None and 0 <= idx < len(self._turn_blocks):
                self._turn_blocks.pop(idx)
            self._thinking_committed = False
            self._thinking_block_index = None
            self._mark_dirty_unlocked()
        self._invalidate()

    def begin_thinking_stream(self) -> None:
        with self._lock:
            self._thinking_streaming = True
            self._thinking_text = ''
            self._thinking_raw = ''
            self._thinking_live_ansi = ''
            self._mark_dirty_unlocked()
        self._invalidate()

    def cancel_thinking_stream(self) -> None:
        with self._lock:
            self._clear_thinking_live_unlocked()
        self._invalidate()

    def update_thinking_stream(self, content: str, *, raw: str = '') -> None:
        if not content.strip():
            return
        ansi = ui_format.render_thinking_panel_to_ansi(content, markdown=False)
        with self._lock:
            self._thinking_streaming = True
            self._thinking_text = content
            if raw:
                self._thinking_raw = raw
            self._thinking_live_ansi = ansi
            self._mark_dirty_unlocked()
        self._invalidate()

    def end_thinking_stream(self, final_content: str | None = None) -> None:
        with self._lock:
            if self._thinking_committed and final_content is None:
                self._clear_thinking_live_unlocked()
                should_render = False
                raw_copy = ''
                text_copy = ''
            else:
                should_render = True
                raw_copy = self._thinking_raw
                text_copy = self._thinking_text

        if not should_render:
            self._invalidate()
            return

        display_text = self._filtered_thinking_for_display(
            final_content=final_content,
            thinking_raw=raw_copy,
            thinking_text=text_copy,
        )
        ansi = (
            ui_format.render_thinking_panel_to_ansi(display_text, markdown=False)
            if display_text.strip()
            else ''
        )
        with self._lock:
            if not ansi:
                self._clear_thinking_live_unlocked()
            else:
                block = ansi if ansi.endswith('\n') else f'{ansi}\n'
                if self._thinking_committed and self._thinking_block_index is not None:
                    idx = self._thinking_block_index
                    if 0 <= idx < len(self._turn_blocks):
                        self._turn_blocks[idx] = block
                    else:
                        self._turn_blocks.append(block)
                        self._thinking_block_index = len(self._turn_blocks) - 1
                else:
                    self._turn_blocks.append(block)
                    self._thinking_block_index = len(self._turn_blocks) - 1
                self._thinking_committed = True
                self._clear_thinking_live_unlocked()
        self._invalidate()

    def render_thinking(self, content: str) -> None:
        display_text = self._filtered_thinking_for_display(
            final_content=content,
            thinking_raw='',
            thinking_text='',
        )
        if not display_text.strip():
            return
        ansi = ui_format.render_thinking_panel_to_ansi(display_text, markdown=False)
        if not ansi:
            return
        block = ansi if ansi.endswith('\n') else f'{ansi}\n'
        with self._lock:
            if self._thinking_committed and self._thinking_block_index is not None:
                idx = self._thinking_block_index
                if 0 <= idx < len(self._turn_blocks):
                    self._turn_blocks[idx] = block
                else:
                    self._turn_blocks.append(block)
                    self._thinking_block_index = len(self._turn_blocks) - 1
            else:
                self._turn_blocks.append(block)
                self._thinking_block_index = len(self._turn_blocks) - 1
            self._thinking_committed = True
            self._mark_dirty_unlocked()
        self._invalidate()

    def render_agent(self, content: str) -> None:
        ansi = ui_format.render_answer_panel_to_ansi(content, markdown=True)
        if not ansi:
            return
        with self._lock:
            self._turn_blocks.append(ansi if ansi.endswith('\n') else f'{ansi}\n')
            self._mark_dirty_unlocked()
        self._invalidate()

    def clear_session(self) -> None:
        """Clear all session transcript blocks (for ``/clear``)."""
        with self._lock:
            self._history = []
            self._turn_blocks = []
            self._streaming = False
            self._stream_text = ''
            self._live_ansi = ''
            self._thinking_streaming = False
            self._thinking_text = ''
            self._thinking_raw = ''
            self._thinking_live_ansi = ''
            self._thinking_committed = False
            self._thinking_block_index = None
            self._spinner = None
            self._mark_dirty_unlocked()
        self._invalidate()

    def commit_turn(self) -> None:
        """Append the finished turn to session history and clear in-flight state."""
        with self._lock:
            pending_text = (
                self._stream_text
                if self._stream_text.strip() and (self._streaming or self._live_ansi)
                else ''
            )
        rendered_pending = (
            ui_format.render_answer_panel_to_ansi(pending_text, markdown=True)
            if pending_text
            else ''
        )
        with self._lock:
            if rendered_pending:
                block = (
                    rendered_pending
                    if rendered_pending.endswith('\n')
                    else f'{rendered_pending}\n'
                )
                self._turn_blocks.append(block)
            self._streaming = False
            self._stream_text = ''
            self._live_ansi = ''
            self._thinking_streaming = False
            self._thinking_text = ''
            self._thinking_raw = ''
            self._thinking_live_ansi = ''
            self._thinking_committed = False
            self._thinking_block_index = None
            self._history.extend(self._turn_blocks)
            self._turn_blocks = []
            self._spinner = None
            self._mark_dirty_unlocked()
        self._invalidate()

    def _compose_transcript_ansi(self) -> str:
        with self._lock:
            parts = list(self._history)
            parts.extend(self._turn_blocks)
            if self._thinking_live_ansi:
                live = self._thinking_live_ansi
                parts.append(live if live.endswith('\n') else f'{live}\n')
            elif self._thinking_streaming and self._thinking_text.strip():
                parts.append(ui_format.plain_thinking_block(self._thinking_text))
            if self._live_ansi:
                live = self._live_ansi
                parts.append(live if live.endswith('\n') else f'{live}\n')
            elif self._streaming and self._stream_text.strip():
                parts.append(ui_format.plain_answer_block(self._stream_text))
            spinner_snapshot = (
                (self._spinner.message, self._spinner.frame)
                if self._spinner is not None
                else None
            )
        if spinner_snapshot is not None:
            message, frame = spinner_snapshot
            spinner = ui_format.render_spinner_to_ansi(message, frame)
            if not spinner:
                spinner = ui_format.plain_spinner_line(message, frame)
            parts.append(spinner if spinner.endswith('\n') else f'{spinner}\n')
        return ''.join(parts)

    def _transcript_lines(self) -> list[str]:
        with self._lock:
            cached = self._cached_lines
        if cached is not None:
            return cached
        text = self._compose_transcript_ansi()
        lines = text.splitlines() if text else []
        with self._lock:
            if self._cached_lines is None:
                self._cached_lines = lines
            return self._cached_lines

    def transcript_line_count(self) -> int:
        """Return the number of terminal rows in the session transcript."""
        return len(self._transcript_lines())

    def visible_transcript_ansi(self, scroll: int, viewport: int) -> tuple[str, int]:
        """
        Return a slice of the transcript for one viewport.

        Returns ``(ansi_text, total_line_count)``. Scroll hints use one row each
        when there is content above or below the visible slice.
        """
        lines = self._transcript_lines()
        total = len(lines)
        if viewport < 1:
            viewport = 1
        if total == 0:
            return '', 0

        if total <= viewport:
            return '\n'.join(lines), total

        max_scroll = max(0, total - max(1, viewport - 1))
        offset = max(0, min(scroll, max_scroll))
        remaining = total - offset

        content_slots = viewport
        if offset > 0:
            content_slots -= 1
        if remaining > content_slots:
            content_slots -= 1
        content_slots = max(1, content_slots)

        visible = lines[offset:offset + content_slots]
        output: list[str] = []
        if offset > 0:
            output.append(scroll_hint_line(direction='up', count=offset))
        output.extend(visible)
        below = max(0, total - offset - len(visible))
        if below > 0:
            output.append(scroll_hint_line(direction='down', count=below))
        return '\n'.join(output[:viewport]), total

    def visible_transcript_plain(self, scroll: int, viewport: int) -> tuple[str, int]:
        """Return a plain-text viewport slice (no ANSI) for the transcript buffer."""
        ansi, total = self.visible_transcript_ansi(scroll, viewport)
        if not ansi:
            return '', total
        plain_lines = [ui_format._plain_from_ansi(line) for line in ansi.splitlines()]
        return '\n'.join(plain_lines), total

    def _to_formatted(self, combined: str) -> Any:
        if not combined:
            return ''
        if ANSI is not None:
            try:
                formatted = ANSI(combined)
                if formatted:
                    return formatted
            except Exception:
                pass
        plain = ui_format._plain_from_ansi(combined)
        return plain if plain else combined

    def get_transcript_formatted_text(self) -> Any:
        """Return the full session transcript from the top of the output pane."""
        return self._to_formatted(self._compose_transcript_ansi())

    def get_viewport_formatted_text(self, scroll: int, viewport: int) -> Any:
        """Return one visible slice of the transcript for the scrollable viewport."""
        text, _total = self.visible_transcript_ansi(scroll, viewport)
        return self._to_formatted(text)
