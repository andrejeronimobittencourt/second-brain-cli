"""Pure Rich and plain-text formatting helpers (no REPL imports)."""

from __future__ import annotations

import os
import re
import shutil
import sys
import textwrap
from collections.abc import Callable
from io import StringIO
from typing import Any

from brain.core.context import get_context
from brain.core.defaults import AppDefaults
from brain.core.sanitize import prewrap_for_terminal, strip_terminal_escapes
from brain.vault.tools import CONTENT_HEAVY_TOOLS

_SPINNER_FRAMES = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'

# ANSI: American National Standards Institute — terminal escape codes for colors/cursor.
# SGR: Select Graphic Rendition — color/style escape sequences (e.g. \x1b[31m).
# Match cursor-motion escapes only; never strip SGR color sequences.
_ANSI_CURSOR_MOTION_RE = re.compile(
    r'\x1b\[[0-9;]*[HfABCDEFGJKSTsu]|'
    r'\x1b\[[0-9;]*K|'
    r'\x1b\].*?(?:\x07|\x1b\\)|'
    r'\x1b\?[0-9;]*[hl]|'
    r'\r',
)
_ANSI_SGR_RE = re.compile(r'\x1b\[[0-9;]*m')

try:
    from rich.console import Console
    from rich.constrain import Constrain
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.markup import escape as _rich_escape
    from rich.panel import Panel
    from rich.theme import Theme

    RICH_AVAILABLE = True
except ImportError:
    Console = None  # type: ignore[misc, assignment]
    Constrain = None  # type: ignore[misc, assignment]
    Live = None  # type: ignore[misc, assignment]
    Markdown = None  # type: ignore[misc, assignment]
    Panel = None  # type: ignore[misc, assignment]
    Theme = None  # type: ignore[misc, assignment]
    _rich_escape = None  # type: ignore[assignment]
    RICH_AVAILABLE = False

try:
    from rich.status import Status as RichStatus

    RICH_STATUS_AVAILABLE = True
except ImportError:
    RichStatus = None  # type: ignore[misc, assignment]
    RICH_STATUS_AVAILABLE = False

# Cached in-memory Rich console keyed by (width, color_system, theme_items).
_CAPTURE_CONSOLE_CACHE: dict[tuple[int, str, tuple[tuple[str, str], ...]], Any] = {}


def escape_rich_markup(text: str) -> str:
    """Strip terminal escapes and escape ``[...]`` so untrusted text cannot inject markup."""
    if not text:
        return ''
    cleaned = strip_terminal_escapes(text)
    if _rich_escape is not None:
        return _rich_escape(cleaned)
    return cleaned


def _strip_ansi_cursor_motion(text: str) -> str:
    """Remove cursor-movement escapes unsuitable for the REPL transcript pane."""
    if not text:
        return ''
    return _ANSI_CURSOR_MOTION_RE.sub('', text)


def _plain_from_ansi(text: str) -> str:
    """Strip ANSI escape sequences to yield plain visible text."""
    if not text:
        return ''
    return _ANSI_SGR_RE.sub('', _strip_ansi_cursor_motion(text))


def _panel_outer_width() -> int:
    ctx = get_context()
    terminal = ctx.defaults.terminal
    safety_pad = terminal.panel_width_safety_columns
    if ctx.repl_display is not None:
        if ctx.repl_terminal_columns > 0:
            return max(terminal.panel_min_outer_width, ctx.repl_terminal_columns - safety_pad)
        return terminal.panel_fallback_outer_width
    candidates: list[int] = []
    for stream in (sys.__stdout__, sys.stdout):
        try:
            if stream is not None and hasattr(stream, 'fileno'):
                candidates.append(shutil.get_terminal_size(stream.fileno()).columns)
                break
        except (OSError, AttributeError, ValueError):
            continue
    try:
        candidates.append(shutil.get_terminal_size().columns)
    except OSError:
        pass
    env_columns = os.environ.get('COLUMNS', '').strip()
    if env_columns.isdigit():
        candidates.append(int(env_columns))
    if ctx.console is not None and ctx.console.width is not None:
        candidates.append(ctx.console.width)
    if not candidates:
        return terminal.panel_fallback_outer_width
    return max(terminal.panel_min_outer_width, min(candidates) - safety_pad)


def repl_transcript_inner_width() -> int:
    """Usable text width for REPL transcript lines (prompts, wrapped prose)."""
    defaults = get_context().defaults
    outer = _panel_outer_width()
    margin = defaults.terminal.panel_inner_margin_columns
    shrink = defaults.terminal.panel_prewrap_shrink_columns
    min_inner = defaults.terminal.prewrap_min_inner_width
    return max(min_inner, outer - margin - shrink)


def _markdown_panel_layout() -> tuple[AppDefaults, int, int]:
    """Return ``(defaults, outer_width, inner_width)`` for markdown panels."""
    defaults = get_context().defaults
    outer = _panel_outer_width()
    margin = defaults.terminal.panel_inner_margin_columns
    shrink = defaults.terminal.panel_prewrap_shrink_columns
    min_inner = defaults.terminal.prewrap_min_inner_width
    inner = max(min_inner, outer - margin - shrink)
    return defaults, outer, inner


def _constrained_markdown(wrapped: str, inner_width: int) -> Any:
    """Wrap Rich Markdown in ``Constrain`` so content never overflows the panel."""
    return Constrain(Markdown(wrapped), width=max(1, inner_width))


def _content_panel(
    content: str,
    *,
    title_rich_markup: str,
    border_style: str,
    markdown: bool,
) -> Any:
    """Build a content-height Rich panel (plain or Markdown body)."""
    defaults, outer, inner = _markdown_panel_layout()
    body_text = content if content.strip() else ' '
    wrapped = prewrap_for_terminal(body_text, inner, defaults)
    body: Any = (
        _constrained_markdown(wrapped, inner)
        if markdown and content.strip()
        else escape_rich_markup(wrapped)
    )
    return Panel(
        body,
        title=title_rich_markup,
        border_style=border_style,
        width=outer,
        padding=(0, 1),
        expand=True,
    )


def _answer_panel(content: str, *, markdown: bool) -> Any:
    """Build the assistant answer panel for streaming and final render."""
    title = escape_rich_markup(get_context().defaults.ui.panel_answer_title)
    return _content_panel(
        content,
        title_rich_markup=f'[agent.name]{title}[/]',
        border_style='cyan',
        markdown=markdown,
    )


def _get_capture_console(*, width: int | None = None) -> Any | None:
    """Return a cached in-memory Rich console for ANSI capture."""
    ctx = get_context()
    if not RICH_AVAILABLE or Console is None or Theme is None or ctx.console is None:
        return None
    target_width = width or _panel_outer_width()
    color_system = ctx.console.color_system or 'standard'
    theme_items = ctx.defaults.ui.rich_theme
    cache_key = (target_width, color_system, theme_items)
    cached = _CAPTURE_CONSOLE_CACHE.get(cache_key)
    if cached is not None:
        cached.file = StringIO()
        return cached
    console = Console(
        file=StringIO(),
        force_terminal=True,
        color_system=color_system,
        width=target_width,
        legacy_windows=False,
        theme=Theme(dict(theme_items)),
    )
    _CAPTURE_CONSOLE_CACHE[cache_key] = console
    return console


def _capture_rich_render(render_fn: Callable[[Any], None]) -> str:
    """Render via a cached Rich console into a captured ANSI string."""
    console = _get_capture_console()
    if console is None:
        return ''
    buffer: StringIO = console.file
    render_fn(console)
    captured = buffer.getvalue()
    if not captured:
        return ''
    stripped = captured.rstrip('\n')
    cleaned = _strip_ansi_cursor_motion(stripped)
    visible = cleaned if cleaned.strip() else _plain_from_ansi(stripped)
    if not visible.strip():
        return ''
    return visible + '\n'


def plain_spinner_line(message: str, frame: int) -> str:
    """Plain spinner row when Rich capture is unavailable."""
    glyph = _SPINNER_FRAMES[frame % len(_SPINNER_FRAMES)]
    return f'{glyph} {message}\n'


def plain_answer_block(content: str) -> str:
    """Plain assistant panel block for the REPL transcript fallback."""
    title = get_context().defaults.ui.panel_answer_title
    return f'\n{title}:\n{content}\n'


def plain_thinking_block(content: str) -> str:
    """Plain reasoning panel block for the REPL transcript fallback."""
    title = get_context().defaults.ui.panel_reasoning_title
    return f'\n{title}:\n{content}\n'


def render_markup_to_ansi(markup: str) -> str:
    """Render one Rich markup string to ANSI (no cursor-movement escapes)."""
    if not markup:
        return ''

    def _render(console: Any) -> None:
        console.print(markup, soft_wrap=True, highlight=False)

    return _capture_rich_render(_render)


def render_spinner_to_ansi(message: str, frame: int) -> str:
    """Render one spinner frame for the REPL output pane."""
    glyph = _SPINNER_FRAMES[frame % len(_SPINNER_FRAMES)]
    ansi = render_markup_to_ansi(
        f'[agent.spinner]{glyph}[/] [agent.info]{escape_rich_markup(message)}[/]',
    )
    if ansi:
        return ansi if ansi.endswith('\n') else f'{ansi}\n'
    return plain_spinner_line(message, frame)


def render_answer_panel_to_ansi(content: str, *, markdown: bool) -> str:
    """Render the assistant answer panel to a static ANSI block."""
    if not RICH_AVAILABLE:
        title = get_context().defaults.ui.panel_answer_title
        return f'\n{title}:\n{content}\n'
    title = escape_rich_markup(get_context().defaults.ui.panel_answer_title)

    def _render(console: Any) -> None:
        terminal = get_context().defaults.terminal
        console.print(
            _content_panel(
                content,
                title_rich_markup=f'[agent.name]{title}[/]',
                border_style='cyan',
                markdown=markdown,
            ),
            crop=terminal.print_crop,
            overflow=terminal.print_overflow,
            soft_wrap=False,
        )

    return _capture_rich_render(_render) or plain_answer_block(content)


def render_info_panel_to_ansi(content: str) -> str:
    """Render a dim bordered panel for CLI status messages (``/stats``, etc.)."""
    if not (content or '').strip():
        return ''
    if not RICH_AVAILABLE:
        return f'{content.strip()}\n'

    def _render(console: Any) -> None:
        defaults, outer, inner = _markdown_panel_layout()
        wrapped = prewrap_for_terminal(content.strip(), inner, defaults)
        safe_body = escape_rich_markup(wrapped)
        terminal = defaults.terminal
        console.print(
            Panel(
                f'[agent.info]{safe_body}[/]',
                border_style='dim',
                width=outer,
                padding=(0, 1),
                expand=True,
            ),
            crop=terminal.print_crop,
            overflow=terminal.print_overflow,
            soft_wrap=False,
        )

    return _capture_rich_render(_render)


def render_thinking_panel_to_ansi(content: str, *, markdown: bool = False) -> str:
    """Render the reasoning panel to a static ANSI block."""
    if not (content or '').strip():
        return ''
    if not RICH_AVAILABLE:
        title = get_context().defaults.ui.panel_reasoning_title
        return f'\n[{title}]\n{content}\n'
    title = escape_rich_markup(get_context().defaults.ui.panel_reasoning_title)

    def _render(console: Any) -> None:
        terminal = get_context().defaults.terminal
        console.print(
            _content_panel(
                content,
                title_rich_markup=f'[agent.info]{title}[/]',
                border_style='dim',
                markdown=markdown,
            ),
            crop=terminal.print_crop,
            overflow=terminal.print_overflow,
            soft_wrap=False,
        )

    return _capture_rich_render(_render) or plain_thinking_block(content)


def preview_tool_args_for_terminal(
    tool_name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    """
    Build a shallow copy of tool *args* suitable for terminal display.

    ``create_note`` / ``edit_note`` show note body length only so large notes
    do not flood the transcript.
    """
    if tool_name not in CONTENT_HEAVY_TOOLS:
        return dict(args)
    preview = dict(args)
    raw = preview.get('content')
    if isinstance(raw, str) and raw:
        preview['content'] = f'{len(raw)} chars'
    return preview


def _format_tool_arg_value(value: Any, *, max_chars: int) -> str:
    """Render one argument value for the terminal, truncating long ``repr`` strings."""
    text = repr(value)
    if len(text) <= max_chars:
        return text
    return f'{text[: max(1, max_chars - 1)]}…'


def format_tool_call_line(
    name: str,
    args: dict[str, Any],
    *,
    width: int,
    max_arg_chars: int,
) -> str:
    """Return a plain tool-call line wrapped to *width* columns."""
    shown = preview_tool_args_for_terminal(name, args)
    arg_parts = [
        f'{key}={_format_tool_arg_value(value, max_chars=max_arg_chars)}'
        for key, value in shown.items()
    ]
    inner = strip_terminal_escapes(f'{name}({", ".join(arg_parts)})')
    prefix = '  ⚙  '
    usable = max(24, width)
    if len(prefix) + len(inner) <= usable:
        return f'{prefix}{inner}'
    return textwrap.fill(
        inner,
        width=max(16, usable - len(prefix)),
        initial_indent=prefix,
        subsequent_indent=' ' * len(prefix),
        break_long_words=True,
        break_on_hyphens=False,
    )
