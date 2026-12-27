"""REPL slash commands, session display seeding, and context stats formatting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from brain.agent.compression import trim_context
from brain.core.bootstrap import fetch_model_context_length
from brain.core.context import get_context
from brain.core.events import EventHandler
from brain.repl.context_meter import non_system_message_count, resolve_context_meter
from brain.repl.display import ReplDisplaySink
from brain.repl.input import ReplInput, refresh_repl_toolbar
from brain.ui import render as ui
from brain.vault.tools import active_vision_model, search_notes

SEARCH_COMMAND = '/search'
MODEL_COMMAND = '/model'
VISION_MODEL_COMMAND = '/vision-model'

SLASH_EXIT_COMMANDS = frozenset({'/exit', '/quit', '/bye'})

HELP_TEXT = """
Available slash commands:
  /help                — show this message
  /clear               — wipe conversation history and start fresh
  /history             — show the number of messages currently in context
  /stats               — context fill, model, and session file path
  /compact             — force-compress older turns into a summary now
  /search <term>       — quick vault-wide search (bypasses the LLM)
  /model <name>        — switch Ollama chat model for this session
  /vision-model <name> — switch vision model for read_image this session
  /exit                — save session and exit (aliases: /quit, /bye)

Input (interactive REPL):
  Enter          — send message
  Esc Enter      — new line (multiline input)
  Ctrl+J         — new line (multiline input)
  Up / Down      — browse input history
  Ctrl+A / E     — start / end of line; Alt+B / F — word back / forward
  Ctrl+C         — save session and exit
  Ctrl+D         — save session and exit (when input is empty)
  Page Up/Down   — scroll transcript
  Mouse wheel    — scroll transcript (hold Shift to select text)
  Shift+Up/Down  — scroll transcript one line
  Ctrl+Up/Down   — scroll transcript one line
  Home / End     — top / bottom of transcript

With --think: Reasoning panel before the final answer (not tool-planning steps).

CLI: --config <file>  (or env SECOND_BRAIN_USER_CONFIG), --think, --resume,
     --stream / --no-stream, --vision-model, --host, --model, --session <name>,
     --print "prompt".

User JSON: ``system_prompt`` replaces the built-in system text when set.
           ``vault_instructions`` is always appended after that base for
           vault- or app-specific hints (e.g. editor plugins, link conventions).
"""


def format_history(messages: list[dict[str, Any]]) -> str:
    """Summarize message counts in the rolling context."""
    counts = {'user': 0, 'assistant': 0, 'tool': 0}
    for msg in messages:
        role = msg.get('role')
        if role in counts:
            counts[role] += 1
    total = sum(counts.values())
    cap = get_context().defaults.limits.max_context_messages
    return (
        f'{total} messages in rolling context (cap {cap}): '
        f'{counts["user"]} user, {counts["assistant"]} assistant, '
        f'{counts["tool"]} tool.'
    )


def format_stats(messages: list[dict[str, Any]]) -> str:
    """Summarize session stats."""
    ctx = get_context()
    count = non_system_message_count(messages)
    message_cap = ctx.defaults.limits.max_context_messages
    used, total = resolve_context_meter(
        last_prompt_tokens=ctx.last_prompt_tokens,
        num_ctx=ctx.num_ctx,
        message_count=count,
        message_cap=message_cap,
    )

    if ctx.num_ctx > 0:
        fill_pct = (used / total * 100) if total else 0
        threshold_pct = ctx.defaults.context_compression.context_fill_ratio * 100
        summary = [
            f'{count} messages in context (cap: {message_cap})',
            (
                f'last prompt {used:,} / {total:,} tokens '
                f'({fill_pct:.0f}% — compresses at {threshold_pct:.0f}%)'
            ),
        ]
    elif total > 0:
        fill_pct = (used / total * 100) if total else 0
        summary = [f'context fill {fill_pct:.0f}% of message cap ({used}/{total})']
    else:
        summary = [f'{count} messages in context (cap: {message_cap})']

    parts = summary + [
        f'model: {ctx.user.ollama_model}',
        f'vision: {active_vision_model()}',
        f'vault: {ctx.vault_path.resolve()}',
        f'ollama: {ctx.user.ollama_host}',
        f'session: {ctx.history_path}',
    ]
    return '\n'.join(parts) + '.'


def final_assistant_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get('role') != 'assistant':
            continue
        if msg.get('tool_calls'):
            continue
        return (msg.get('content') or '').strip()
    return ''


def build_slash_handlers(
    *,
    system_msg: dict[str, Any],
    messages: list[dict[str, Any]],
    on_event: EventHandler | None,
) -> dict[str, Callable[[], None]]:
    """Return slash-command handlers that mutate the shared ``messages`` list."""

    def _slash_help() -> None:
        ui.print_info(HELP_TEXT.strip())

    def _slash_clear() -> None:
        ctx = get_context()
        messages.clear()
        messages.append(system_msg)
        ctx.last_prompt_tokens = 0
        if ctx.history_path.exists():
            ctx.history_path.unlink()
        sink = ctx.repl_display
        if sink is not None:
            sink.clear_session()
        ui.print_info('Conversation cleared.')
        refresh_repl_toolbar()

    def _slash_history() -> None:
        ui.print_info(format_history(messages))

    def _slash_stats() -> None:
        ui.print_info(format_stats(messages))

    def _slash_compact() -> None:
        before = non_system_message_count(messages)
        trimmed = trim_context(messages, force=True, on_event=on_event)
        messages.clear()
        messages.extend(trimmed)
        after = non_system_message_count(messages)
        ui.print_info(f'Compacted context: {before} → {after} messages.')
        refresh_repl_toolbar()

    return {
        '/help': _slash_help,
        '/clear': _slash_clear,
        '/history': _slash_history,
        '/stats': _slash_stats,
        '/compact': _slash_compact,
    }


def seed_repl_display(
    sink: ReplDisplaySink,
    *,
    repl: ReplInput | None,
    resume: bool,
    messages: list[dict[str, Any]],
) -> None:
    """Append startup banners to the full-screen REPL transcript."""
    _ = repl
    ctx = get_context()
    sink.append_session_rich(
        "[agent.info]Second Brain CLI — Type '/help' for commands and input keys.[/]\n",
    )
    if ctx.vault_path_defaulted:
        sink.append_session_rich(
            '[agent.error]✗  vault_path is not set in your user JSON — defaulting to the '
            'script directory. Set vault_path to your Markdown vault folder.[/]',
        )
    if resume:
        prior_count = non_system_message_count(messages)
        if prior_count:
            sink.append_session_rich(
                f'[agent.info]Resumed previous session ({prior_count} messages loaded).[/]\n',
            )
        else:
            sink.append_session_rich(
                '[agent.info]No saved session found — starting fresh.[/]\n',
            )


def print_fallback_startup_banners(
    repl: ReplInput,
    *,
    resume: bool,
    messages: list[dict[str, Any]],
) -> None:
    """Display startup warnings and resume status when running basic ``input()`` mode."""
    ctx = get_context()
    ui.print_info("Second Brain CLI — Type '/help' for commands.")
    if ctx.vault_path_defaulted:
        ui.print_error(
            'vault_path is not set in your user JSON — defaulting to the '
            'script directory. Set vault_path to your Markdown vault folder.',
        )
    reason = repl.fallback_reason or 'unknown'
    ui.print_info(
        f'Line editor unavailable ({reason}) — using basic input. '
        'Install prompt_toolkit for arrow keys and history.',
    )
    if resume:
        prior_count = non_system_message_count(messages)
        if prior_count:
            ui.print_info(f'Resumed previous session ({prior_count} messages loaded).')
        else:
            ui.print_info('No saved session found — starting fresh.')


def handle_prefixed_command(user_input: str) -> bool:
    """
    Handle ``/search``, ``/model``, ``/vision-model`` (with or without args)
    and unknown ``/...`` commands.

    Returns True when the line was consumed as a slash command.
    """
    stripped = user_input.strip()
    if not stripped.startswith('/'):
        return False

    parts = stripped.split(None, 1)
    command = parts[0].lower()
    argument = parts[1].strip() if len(parts) > 1 else ''
    ctx = get_context()

    if command == SEARCH_COMMAND:
        if argument:
            ui.print_info(str(search_notes(argument)))
        else:
            ui.print_error(f'Usage: {SEARCH_COMMAND} <term>')
        return True

    if command == MODEL_COMMAND:
        if argument:
            ctx.user = replace(ctx.user, ollama_model=argument)
            ctx.num_ctx = fetch_model_context_length(
                ctx.ollama_client,
                argument,
                configured_num_ctx=ctx.user.ollama_num_ctx,
                default_runtime_cap=ctx.defaults.model.default_runtime_num_ctx,
            )
            ctx.last_prompt_tokens = 0
            ui.print_info(f'Chat model switched to {argument}.')
            refresh_repl_toolbar()
        else:
            ui.print_error(f'Usage: {MODEL_COMMAND} <model-name>')
        return True

    if command == VISION_MODEL_COMMAND:
        if argument:
            ctx.vision_model_override = argument
            ui.print_info(f'Vision model switched to {argument}.')
            refresh_repl_toolbar()
        else:
            ui.print_error(f'Usage: {VISION_MODEL_COMMAND} <model-name>')
        return True

    ui.print_error(f"Unknown command '{command}'. Type /help for available commands.")
    return True
