"""Ollama streaming chat, message sanitization, and assistant UI finalization."""

from __future__ import annotations

import logging
import sys
from typing import Any

from brain.core.bootstrap import fetch_model_context_length
from brain.core.context import get_context
from brain.core.messages import msg_to_dict
from brain.core.retry import retry_call
from brain.core.sanitize import extract_display_thinking, sanitize_assistant_text
from brain.core.truncate import truncate_for_model
from brain.repl.display_port import (
    PlainTtyDisplayPort,
    ReplDisplayPort,
    RichConsoleDisplayPort,
    active_display_port,
    set_display_port,
)
from brain.ui import render as ui
from brain.vault.tools import TOOL_LIST

logger = logging.getLogger(__name__)


def _chunk_message(chunk: Any) -> Any:
    if isinstance(chunk, dict):
        return chunk.get('message') or {}
    return getattr(chunk, 'message', None) or {}


def _stream_text_deltas(msg: Any) -> tuple[str, str]:
    """Return ``(content_delta, thinking_delta)`` from one streamed message object."""
    if msg is None:
        return '', ''
    if hasattr(msg, 'content'):
        content_raw = msg.content
    elif isinstance(msg, dict):
        content_raw = msg.get('content')
    else:
        content_raw = ''
    content = (
        content_raw
        if isinstance(content_raw, str)
        else (str(content_raw) if content_raw is not None else '')
    )

    if hasattr(msg, 'thinking'):
        thinking_raw = getattr(msg, 'thinking', None)
    elif isinstance(msg, dict):
        thinking_raw = msg.get('thinking')
    else:
        thinking_raw = ''
    thinking = (
        thinking_raw
        if isinstance(thinking_raw, str)
        else (str(thinking_raw) if thinking_raw is not None else '')
    )
    return content, thinking


def _raw_tool_calls(msg: Any) -> Any:
    """Return ``tool_calls`` from a chunk message, or ``None`` if absent / empty."""
    if msg is None:
        return None
    tool_calls = msg.get('tool_calls') if isinstance(msg, dict) else getattr(msg, 'tool_calls', None)
    return tool_calls if tool_calls else None


def reset_thinking_display_state() -> None:
    """Clear in-flight reasoning UI before a new model round (keep turn commit flag)."""
    port = active_display_port()
    port.cancel_thinking()
    port.last_thinking_streamed_to_tty = False
    set_display_port(port)


def discard_thinking_display() -> None:
    """Drop buffered reasoning without keeping a panel (tool-planning rounds)."""
    active_display_port().discard_thinking()


def commit_thinking_display(raw_thinking: str, *, think: bool, print_mode: bool) -> None:
    """Commit filtered reasoning once for the final answer (never tool rounds)."""
    if not think or print_mode or not raw_thinking.strip():
        return
    port = active_display_port()
    if port.has_committed_thinking():
        return
    extracted = extract_display_thinking(raw_thinking, streaming=False)
    if not extracted:
        discard_thinking_display()
        return
    text = sanitize_assistant_text(extracted, get_context())
    port = active_display_port()
    if isinstance(port, ReplDisplayPort):
        port.commit_thinking(raw_thinking, final_content=text)
        return
    if ui.thinking_stream_is_active():
        ui.end_thinking_stream(final_content=text)
    elif not port.last_thinking_streamed_to_tty:
        port.print_thinking_panel(text)


def finalize_assistant_answer(
    visible: str,
    empty_fallback: str,
    *,
    print_mode: bool,
    was_streamed: bool,
    content_echoed_to_tty: bool,
) -> None:
    """Commit streamed or buffered assistant text to the UI."""
    port = active_display_port()
    if print_mode:
        port.last_answer_streamed_to_tty = content_echoed_to_tty
        return
    if not was_streamed:
        ui.print_agent(visible if visible else empty_fallback)
        return
    if (
        content_echoed_to_tty
        or ui.answer_stream_is_active()
        or port.has_live_answer()
    ):
        ui.end_answer_stream(final_content=visible if visible else None)
        return
    if not visible:
        ui.cancel_answer_stream()
        ui.print_agent(empty_fallback)
        return
    ui.print_agent(visible)


def _sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Prepare messages for Ollama JSON serialization:
    - Strip lone surrogates from content strings.
    - Drop historical ``thinking`` and null metadata fields so prior chain-of-thought
      does not bloat the prompt or confuse chat templates.
    """
    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        clean: dict[str, Any] = {'role': msg.get('role', 'user')}
        content = msg.get('content')
        if isinstance(content, str) and any('\uD800' <= ch <= '\uDFFF' for ch in content):
            content = content.encode('utf-8', errors='replace').decode('utf-8')
        clean['content'] = content if content is not None else ''
        if msg.get('tool_calls'):
            clean['tool_calls'] = msg['tool_calls']
        if msg.get('name'):
            clean['name'] = msg['name']
        sanitized.append(clean)
    return sanitized


def truncate_tool_result(text: str) -> str:
    limits = get_context().defaults.limits
    return truncate_for_model(
        text,
        max_lines=limits.max_tool_result_lines,
        max_bytes=limits.max_tool_result_bytes,
    )


def agent_chat(
    messages: list[dict[str, Any]],
    think: bool,
    *,
    stream_answers: bool = False,
    print_mode: bool = False,
) -> tuple[Any, bool, bool]:
    """Call Ollama with streaming.

    Returns ``(response, was_streamed, assistant_content_echoed_to_stdout)``.

    The wait indicator starts **before** ``Client.chat`` returns: some Ollama
    stacks answer with a complete dict (non-streaming) while ``stream=True``,
    so the spinner must cover the whole HTTP wait, not only the stream loop.
    """
    ctx = get_context()
    kwargs: dict[str, Any] = {
        'model': ctx.user.ollama_model,
        'messages': _sanitize_messages(messages),
        'tools': TOOL_LIST,
        'stream': True,
    }
    if ctx.explicit_num_ctx and ctx.num_ctx > 0:
        kwargs['options'] = {'num_ctx': ctx.num_ctx}
    if think:
        kwargs['think'] = True

    port = active_display_port()
    repl_active = ctx.repl_display is not None
    use_rich = repl_active or isinstance(port, (ReplDisplayPort, RichConsoleDisplayPort))
    live_stream = stream_answers and (use_rich or print_mode or repl_active)
    wait_message = (
        ctx.defaults.ui.cli_generation_wait_message_think
        if think
        else ctx.defaults.ui.cli_generation_wait_message
    )
    wait = ui.generation_wait_start(wait_message)
    wait_open = True
    final: Any = None
    streamed_any = False
    content_echoed_to_tty = False
    content_chunks: list[str] = []
    thinking_chunks: list[str] = []
    has_non_whitespace_content = False
    has_non_whitespace_thinking = False
    last_tool_calls: Any = None
    tool_round = False
    reset_thinking_display_state()

    try:
        def _start_chat() -> Any:
            try:
                return ctx.ollama_client.chat(**kwargs)
            except TypeError:
                if think:
                    ui.print_error(
                        '--think was ignored: upgrade the `ollama` Python package so '
                        'Client.chat() accepts think= (needs a recent ollama package).',
                    )
                    kwargs.pop('think', None)
                    return ctx.ollama_client.chat(**kwargs)
                raise

        resp = retry_call(_start_chat, ctx.defaults.retry)

        if isinstance(resp, dict):
            return resp, False, False

        for chunk in resp:
            final = chunk
            msg = _chunk_message(chunk)
            content_piece, thinking_piece = _stream_text_deltas(msg)
            tool_calls = _raw_tool_calls(msg)
            if tool_calls:
                last_tool_calls = tool_calls
                tool_round = True
                if ui.answer_stream_is_active():
                    ui.cancel_answer_stream()
                discard_thinking_display()

            if content_piece:
                content_chunks.append(content_piece)
                if content_piece.strip():
                    has_non_whitespace_content = True
                if live_stream and not tool_round and has_non_whitespace_content:
                    if wait_open:
                        wait.finish()
                        wait_open = False
                    if (
                        think
                        and not print_mode
                        and not port.has_committed_thinking()
                        and has_non_whitespace_thinking
                    ):
                        full_thinking = ''.join(thinking_chunks)
                        if not ui.thinking_stream_is_active():
                            ui.reveal_thinking_before_answer(full_thinking)
                        commit_thinking_display(
                            full_thinking,
                            think=think,
                            print_mode=print_mode,
                        )
                    if not ui.answer_stream_is_active():
                        plain = print_mode or isinstance(port, PlainTtyDisplayPort)
                        ui.begin_answer_stream(plain=plain)
                    ui.write_answer_delta(content_piece)
                    content_echoed_to_tty = True
                elif isinstance(port, PlainTtyDisplayPort) and not repl_active:
                    if wait_open:
                        wait.finish()
                        wait_open = False
                    sys.stdout.write(content_piece)
                    sys.stdout.flush()
                    content_echoed_to_tty = True
                streamed_any = True

            if thinking_piece:
                thinking_chunks.append(thinking_piece)
                if thinking_piece.strip():
                    has_non_whitespace_thinking = True
                streamed_any = True

        if tool_round:
            discard_thinking_display()
        elif (
            think
            and has_non_whitespace_thinking
            and not port.has_committed_thinking()
            and ui.thinking_stream_is_active()
        ):
            commit_thinking_display(
                ''.join(thinking_chunks),
                think=think,
                print_mode=print_mode,
            )

        if ui.answer_stream_is_active():
            defer_finalize = live_stream and use_rich and not print_mode
            if not defer_finalize:
                ui.end_answer_stream()
        elif content_echoed_to_tty and not live_stream:
            sys.stdout.write('\n')
            sys.stdout.flush()

        if final is None:
            return {'message': {'role': 'assistant', 'content': ''}}, False, False

        assembled_content = ''.join(content_chunks)
        assembled_thinking = ''.join(thinking_chunks)

        if isinstance(final, dict):
            out: dict[str, Any] = dict(final)
            inner = msg_to_dict(out.get('message') or {})
        else:
            out = msg_to_dict(final)
            inner = msg_to_dict(out.get('message') or out)

        if assembled_content and len(assembled_content) >= len(inner.get('content') or ''):
            inner['content'] = assembled_content
        if assembled_thinking and len(assembled_thinking) >= len(inner.get('thinking') or ''):
            inner['thinking'] = assembled_thinking

        if last_tool_calls is not None:
            inner['tool_calls'] = last_tool_calls

        out['message'] = inner

        prompt_tokens = (
            final.get('prompt_eval_count')
            if isinstance(final, dict)
            else getattr(final, 'prompt_eval_count', 0)
        ) or 0
        if prompt_tokens:
            ctx.last_prompt_tokens = int(prompt_tokens)
            if ctx.num_ctx == 0:
                detected_ctx = fetch_model_context_length(
                    ctx.ollama_client,
                    ctx.user.ollama_model,
                )
                if detected_ctx > 0:
                    ctx.num_ctx = detected_ctx
            refresh = ctx.repl_ui_refresh
            if refresh is not None:
                refresh()

        return out, streamed_any, content_echoed_to_tty
    except Exception:
        if ui.answer_stream_is_active():
            ui.cancel_answer_stream()
        if ui.thinking_stream_is_active():
            ui.cancel_thinking_stream()
        raise
    finally:
        wait.finish()
