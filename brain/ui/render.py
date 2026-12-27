"""Terminal UI facade bound to ``ApplicationContext`` and ``DisplayPort``."""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any

from brain.core.context import get_context
from brain.repl.display_port import ReplDisplayPort, active_display_port
from brain.ui.format import (
    RICH_AVAILABLE,
    RICH_STATUS_AVAILABLE,
    Live,
    RichStatus,
    _answer_panel,
    _panel_outer_width,
    _plain_from_ansi,
    _strip_ansi_cursor_motion,
    escape_rich_markup,
    format_tool_call_line,
    plain_answer_block,
    plain_spinner_line,
    plain_thinking_block,
    preview_tool_args_for_terminal,
    render_answer_panel_to_ansi,
    render_info_panel_to_ansi,
    render_markup_to_ansi,
    render_spinner_to_ansi,
    render_thinking_panel_to_ansi,
    repl_transcript_inner_width,
)

logger = logging.getLogger(__name__)

__all__ = [
    'GenerationWaitHandle',
    'RICH_AVAILABLE',
    'RICH_STATUS_AVAILABLE',
    'Live',
    'RichStatus',
    '_answer_panel',
    '_panel_outer_width',
    '_plain_from_ansi',
    '_strip_ansi_cursor_motion',
    'answer_stream_is_active',
    'begin_answer_stream',
    'cancel_answer_stream',
    'cancel_thinking_stream',
    'end_answer_stream',
    'end_thinking_stream',
    'escape_rich_markup',
    'format_tool_call_line',
    'generation_wait_start',
    'plain_answer_block',
    'plain_spinner_line',
    'plain_thinking_block',
    'preview_tool_args_for_terminal',
    'print_agent',
    'print_error',
    'print_info',
    'print_terminal_info',
    'print_tool',
    'render_answer_panel_to_ansi',
    'render_info_panel_to_ansi',
    'render_markup_to_ansi',
    'render_spinner_to_ansi',
    'render_thinking_panel_to_ansi',
    'repl_transcript_inner_width',
    'reveal_thinking_before_answer',
    'sync_thinking_display_stream',
    'thinking_stream_is_active',
    'write_answer_delta',
]


def _repl_display_sink() -> Any:
    """Return the active REPL display sink, if any."""
    return get_context().repl_display


def _active_console() -> Any:
    """Return the Rich console wired to the current ``sys.stdout``."""
    console = get_context().console
    if console is not None:
        console.file = sys.stdout
    return console


class _PlainLineSpinner:
    """Minimal TTY line animation when Rich ``Status`` is unavailable."""

    def __init__(self, message: str) -> None:
        self._message = message
        self._stop = threading.Event()
        self._frames = '|/-\\'
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        frame_index = 0
        while not self._stop.is_set():
            glyph = self._frames[frame_index % len(self._frames)]
            sys.stdout.write(f'\r{self._message} {glyph}\x1b[K')
            sys.stdout.flush()
            if self._stop.wait(0.1):
                break
            frame_index += 1

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        sys.stdout.write('\r\x1b[K')
        sys.stdout.flush()


class GenerationWaitHandle:
    """
    Transient spinner until the first streamed model activity.

    Call :meth:`finish` once content, thinking, or tool calls begin.
    :meth:`finish` is idempotent and safe from a ``finally`` block.
    """

    def __init__(self, message: str, spinner_name: str) -> None:
        self._finished = False
        self._status: Any = None
        self._plain: _PlainLineSpinner | None = None
        self._repl_sink = _repl_display_sink()
        if self._repl_sink is not None:
            self._repl_sink.start_spinner(message, spinner_name)
            return
        console = _active_console()
        if (
            RICH_AVAILABLE
            and RICH_STATUS_AVAILABLE
            and RichStatus is not None
            and console is not None
        ):
            try:
                self._status = RichStatus(
                    f'[agent.info]{escape_rich_markup(message)}[/]',
                    console=console,
                    spinner=spinner_name,
                )
                self._status.start()
            except Exception:
                logger.debug(
                    'Rich Status spinner unavailable; falling back to plain spinner',
                    exc_info=True,
                )
                self._status = None
        if self._status is None and sys.stdout.isatty():
            self._plain = _PlainLineSpinner(message)

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        if self._repl_sink is not None:
            self._repl_sink.stop_spinner()
            return
        if self._status is not None:
            self._status.stop()
            self._status = None
        if self._plain is not None:
            self._plain.stop()
            self._plain = None


def generation_wait_start(message: str) -> GenerationWaitHandle:
    """Show a loading indicator until :meth:`GenerationWaitHandle.finish` runs."""
    spinner = get_context().defaults.terminal.cli_generation_spinner
    return GenerationWaitHandle(message, spinner)


def print_agent(content: str) -> None:
    """Render a pre-sanitized assistant response to the active display."""
    active_display_port().print_agent_panel(content)


def print_tool(name: str, args: dict[str, Any]) -> None:
    ctx = get_context()
    plain = format_tool_call_line(
        name,
        args,
        width=repl_transcript_inner_width(),
        max_arg_chars=ctx.defaults.limits.max_tool_arg_chars,
    )
    markup = f'[agent.tool]{escape_rich_markup(plain)}[/]'
    sink = _repl_display_sink()
    if sink is not None:
        sink.append_rich(markup)
        return
    if ctx.console is not None:
        ctx.console.print(markup)
    else:
        print(plain)


def print_error(message: str) -> None:
    safe = escape_rich_markup(message)
    sink = _repl_display_sink()
    if sink is not None:
        sink.append_rich(f'[agent.error]✗  {safe}[/]')
        return
    console = get_context().console
    if console is not None:
        console.print(f'[agent.error]✗  {safe}[/]')
    else:
        print(f'ERROR: {message}')


def print_info(message: str) -> None:
    sink = _repl_display_sink()
    if sink is not None:
        sink.append_info_panel(message)
        return
    console = get_context().console
    if console is not None:
        console.print(f'[agent.info]{escape_rich_markup(message)}[/]')
    else:
        print(message)


def print_terminal_info(message: str) -> None:
    """Write an info line to the real TTY (for example after the REPL UI exits)."""
    text = message.strip()
    if not text:
        return
    out = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
    ctx = get_context()
    if RICH_AVAILABLE and ctx.console is not None:
        from rich.console import Console
        from rich.theme import Theme

        console = Console(
            file=out,
            force_terminal=True,
            color_system=ctx.console.color_system or 'standard',
            theme=Theme(dict(ctx.defaults.ui.rich_theme)),
        )
        console.print(f'[agent.info]{escape_rich_markup(text)}[/]')
        return
    print(text, file=out)


def cancel_answer_stream() -> None:
    """Abort the active answer stream without committing a panel."""
    active_display_port().cancel_answer()


def begin_answer_stream(*, plain: bool = False) -> None:
    """Start streaming an assistant reply."""
    active_display_port().begin_answer(plain=plain)


def write_answer_delta(text: str) -> None:
    """Append one streamed token chunk to the active answer stream."""
    active_display_port().write_answer_delta(text)


def end_answer_stream(*, final_content: str | None = None) -> None:
    """Finish the active answer stream and commit the finalized panel."""
    active_display_port().end_answer(final_content=final_content)


def answer_stream_is_active() -> bool:
    """Return True while an answer stream is in progress."""
    return active_display_port().answer_is_active()


def thinking_stream_is_active() -> bool:
    """Return True while a reasoning stream is in progress."""
    return active_display_port().thinking_is_active()


def cancel_thinking_stream() -> None:
    """Abort the active reasoning stream without committing a panel."""
    active_display_port().cancel_thinking()


def reveal_thinking_before_answer(raw_thinking: str) -> None:
    """Show buffered filtered reasoning immediately before the answer panel."""
    active_display_port().reveal_thinking_before_answer(raw_thinking)


def sync_thinking_display_stream(raw_thinking: str, *, displayed_prefix: str) -> str:
    """Stream display-ready reasoning; returns the prefix already shown."""
    return active_display_port().sync_thinking_display(
        raw_thinking,
        displayed_prefix=displayed_prefix,
    )


def end_thinking_stream(*, final_content: str | None = None) -> None:
    """Finish the active reasoning stream and commit the panel."""
    port = active_display_port()
    raw = ''
    if isinstance(port, ReplDisplayPort):
        raw = port.thinking.raw
    port.commit_thinking(raw, final_content=final_content)
