"""Context trimming, history persistence, and rolling summarization."""

from __future__ import annotations

import json
import logging
from typing import Any

from brain.core.context import get_context
from brain.core.context_messages import (
    split_messages_pair_aware,
    truncate_messages_pair_aware,
)
from brain.core.events import EventHandler, emit_agent_event
from brain.core.messages import msg_to_dict, parse_tool_arguments
from brain.core.retry import retry_call
from brain.core.sanitize import sanitize_assistant_text
from brain.core.session import load_history, save_history
from brain.ui import render as ui

logger = logging.getLogger(__name__)

_READ_NOTE_TOOLS = frozenset({
    'read_note',
    'list_directory',
    'get_backlinks',
    'search_by_tag',
    'search_notes',
    'read_image',
})

_MODIFY_NOTE_TOOLS = frozenset({
    'create_note',
    'edit_note',
    'patch_note',
    'move_note',
    'rename_note',
    'delete_note',
    'update_frontmatter',
    'create_folder',
    'delete_folder',
})


def _tool_calls_brief(tool_calls: Any) -> str:
    """Compact JSON preview of tool calls for summarizer input."""
    if not tool_calls:
        return ''
    try:
        return json.dumps(tool_calls, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(tool_calls)


def _note_ref_from_tool(name: str, args: dict[str, Any]) -> str | None:
    """Extract a vault-relative note or folder reference from a tool call."""
    if name in {'read_note', 'get_backlinks', 'edit_note', 'patch_note', 'delete_note', 'update_frontmatter'}:
        return str(args.get('note_title', '')).strip() or None
    if name == 'list_directory':
        path = str(args.get('relative_path', '')).strip()
        return f'{path}/' if path else '(vault root)/'
    if name == 'create_note':
        title = str(args.get('note_title', '')).strip()
        folder = str(args.get('folder', '')).strip()
        if not title:
            return None
        return f'{folder}/{title}' if folder else title
    if name == 'move_note':
        title = str(args.get('note_title', '')).strip()
        dest = str(args.get('destination_folder', '')).strip()
        if title and dest:
            return f'{title} → {dest}/'
        return title or None
    if name == 'rename_note':
        old = str(args.get('note_title', '')).strip()
        new = str(args.get('new_title', '')).strip()
        if old and new:
            return f'{old} → {new}'
        return old or new or None
    if name in {'create_folder', 'delete_folder', 'read_image'}:
        return str(args.get('relative_path', '')).strip() or None
    if name == 'search_notes':
        query = str(args.get('query', '')).strip()
        return f'search:{query}' if query else None
    if name == 'search_by_tag':
        tag = str(args.get('tag', '')).strip()
        return f'tag:{tag}' if tag else None
    return None


def vault_activity_from_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Collect note/folder paths read vs changed from assistant tool_calls."""
    reads: list[str] = []
    modified: list[str] = []
    seen_reads: set[str] = set()
    seen_modified: set[str] = set()
    for msg in messages:
        if msg.get('role') != 'assistant':
            continue
        raw_tool_calls = msg.get('tool_calls')
        if not raw_tool_calls:
            continue
        for tool_call in raw_tool_calls if isinstance(raw_tool_calls, list) else []:
            fn = (tool_call.get('function') if isinstance(tool_call, dict) else {}) or {}
            tool_name = str(fn.get('name', ''))
            tool_args = parse_tool_arguments(fn.get('arguments', {}))
            ref = _note_ref_from_tool(tool_name, tool_args)
            if not ref:
                continue
            if tool_name in _READ_NOTE_TOOLS and ref not in seen_modified:
                if ref not in seen_reads:
                    reads.append(ref)
                    seen_reads.add(ref)
            elif tool_name in _MODIFY_NOTE_TOOLS:
                if ref not in seen_modified:
                    modified.append(ref)
                    seen_modified.add(ref)
    return reads, modified


def _format_dropped_transcript(
    dropped: list[dict[str, Any]],
    chars_per_message: int,
) -> str:
    """Flatten dropped chat messages into plain text for the summarizer."""
    blocks: list[str] = []
    for msg in dropped:
        role = str(msg.get('role', '?'))
        name = msg.get('name')
        name_suffix = f' ({name})' if name else ''
        content = msg.get('content')
        text = content if isinstance(content, str) else ''
        if len(text) > chars_per_message:
            text = text[:chars_per_message] + '\n…[truncated]'
        extra = ''
        tool_calls = msg.get('tool_calls')
        if tool_calls:
            brief = _tool_calls_brief(tool_calls)
            if len(brief) > chars_per_message:
                brief = brief[:chars_per_message] + '…[truncated]'
            extra = f'\n[tool_calls: {brief}]'
        blocks.append(f'{role}{name_suffix}:\n{text}{extra}')
    reads, modified = vault_activity_from_messages(dropped)
    if reads:
        blocks.append('Notes read:\n' + '\n'.join(f'- {path}' for path in reads))
    if modified:
        blocks.append('Notes changed:\n' + '\n'.join(f'- {path}' for path in modified))
    return '\n\n---\n\n'.join(blocks)


def summarize_dropped_turns(dropped: list[dict[str, Any]]) -> str | None:
    """
    Ask the chat model (no tools, non-streaming) to compress *dropped* turns.

    Returns stripped summary text, or ``None`` if the call fails or yields
    empty content.
    """
    ctx = get_context()
    compression = ctx.defaults.context_compression
    transcript = _format_dropped_transcript(
        dropped,
        compression.max_transcript_chars_per_message,
    )
    user_turn = (
        f'Summarize the following prior conversation transcript in at most '
        f'{compression.max_summary_lines} short lines of plain text (no fenced code '
        'blocks). Output ONLY the summary — do not continue the conversation '
        'or answer any questions from the transcript.\n\n'
        f'<conversation>\n{transcript}\n</conversation>'
    )
    chat_kwargs: dict[str, Any] = {
        'model': ctx.user.ollama_model,
        'messages': [
            {'role': 'system', 'content': compression.summarizer_system_prompt},
            {'role': 'user', 'content': user_turn},
        ],
        'stream': False,
    }
    if ctx.explicit_num_ctx and ctx.num_ctx > 0:
        chat_kwargs['options'] = {'num_ctx': ctx.num_ctx}
    response = retry_call(
        lambda: ctx.ollama_client.chat(**chat_kwargs),
        ctx.defaults.retry,
    )
    raw_msg = (
        response.get('message')
        if isinstance(response, dict)
        else getattr(response, 'message', response)
    )
    parsed = msg_to_dict(raw_msg)
    body = (parsed.get('content') or '').strip()
    return body or None


def load_agent_history() -> list[dict[str, Any]]:
    ctx = get_context()
    return load_history(
        ctx.history_path,
        max_messages=None,
        on_error=ui.print_error,
    )


def save_agent_history(messages: list[dict[str, Any]]) -> None:
    ctx = get_context()
    save_history(
        ctx.history_path,
        messages,
        max_messages=None,
        on_error=ui.print_error,
    )


def trim_context(
    messages: list[dict[str, Any]],
    *,
    force: bool = False,
    on_event: EventHandler | None = None,
) -> list[dict[str, Any]]:
    """
    Trim non-system context, optionally compressing evicted turns into a summary.

    **Trigger logic** (two independent signals, either fires compression):

    1. *Token fill* — when Ollama reported ``num_ctx`` and the last response
       included ``prompt_eval_count``, compress when prompt tokens consumed
       at least ``context_fill_ratio`` of the model's context budget.
    2. *Message count* — fallback cap (``max_context_messages``).

    Resets ``ctx.last_prompt_tokens`` whenever messages are evicted so stale
    token measurements cannot trigger repeated spurious compactions.
    """
    ctx = get_context()
    compression = ctx.defaults.context_compression
    cap = ctx.defaults.limits.max_context_messages
    system_msgs = [msg for msg in messages if msg.get('role') == 'system']
    rest = [msg for msg in messages if msg.get('role') != 'system']

    token_pressure = False
    if ctx.num_ctx > 0 and ctx.last_prompt_tokens > 0:
        fill_ratio = ctx.last_prompt_tokens / ctx.num_ctx
        token_pressure = fill_ratio >= compression.context_fill_ratio
        logger.debug(
            'Token fill: %d / %d = %.1f%% (threshold %.0f%%)',
            ctx.last_prompt_tokens,
            ctx.num_ctx,
            fill_ratio * 100,
            compression.context_fill_ratio * 100,
        )

    dropped, kept = split_messages_pair_aware(rest, cap)

    if (force or (token_pressure and not dropped)) and len(rest) > 1:
        split_cap = max(1, len(rest) // 2)
        dropped, kept = split_messages_pair_aware(rest, split_cap)

    if not dropped:
        return system_msgs + kept

    ctx.last_prompt_tokens = 0

    if not compression.enabled or cap < 2:
        return system_msgs + kept

    summary_body: str | None = None
    emit_agent_event(on_event, 'compact_start', reason='force' if force else 'threshold')
    wait = ui.generation_wait_start(ctx.defaults.ui.cli_compression_wait_message)
    try:
        summary_body = summarize_dropped_turns(dropped)
    except Exception as exc:
        logger.warning('Rolling context summary failed: %s', exc, exc_info=True)
        ui.print_error(
            f'Could not compress prior context ({exc}); oldest messages were dropped.',
        )
    finally:
        wait.finish()

    emit_agent_event(on_event, 'compact_end', success=bool(summary_body))

    if not summary_body:
        return system_msgs + kept

    summary_body = sanitize_assistant_text(summary_body, ctx)
    label = compression.summary_message_label.strip()
    summary_msg: dict[str, Any] = {
        'role': 'assistant',
        'content': f'{label}\n\n{summary_body}' if label else summary_body,
    }

    tail_cap = cap - 1
    kept_tail = truncate_messages_pair_aware(kept, tail_cap) if tail_cap >= 1 else []
    return system_msgs + [summary_msg] + kept_tail
