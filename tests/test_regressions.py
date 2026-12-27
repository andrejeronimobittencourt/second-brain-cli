"""Regression tests for critical and medium bug fixes."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

from brain.agent.compression import trim_context
from brain.agent.tool_loop import run_tool_loop
from brain.core.context import set_context
from brain.core.events import AgentEvent
from brain.repl.commands import build_slash_handlers, handle_prefixed_command
from brain.vault.catalog import get_vault_catalog
from brain.vault.tools import (
    create_folder,
    create_note,
    delete_folder,
    edit_note,
    get_backlinks,
    get_current_time,
    patch_note,
    read_note,
    rename_note,
)
from tests.conftest import MockOllamaClient


def test_token_pressure_triggers_compression_below_message_cap(ctx_compress):
    ctx_compress.num_ctx = 1000
    ctx_compress.last_prompt_tokens = 850  # 85% >= 75% threshold
    messages = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'q1'},
        {'role': 'assistant', 'content': 'a1'},
        {'role': 'user', 'content': 'q2'},
        {'role': 'assistant', 'content': 'a2'},
    ]
    result = trim_context(messages)
    assert any('[Prior context' in (m.get('content') or '') for m in result)
    assert ctx_compress.last_prompt_tokens == 0


def test_normal_prose_mentioning_overflow_does_not_retry(ctx):
    client = MockOllamaClient()
    client.queue_response({
        'message': {
            'role': 'assistant',
            'content': 'The error "prompt too long" happens when context fills up.',
        },
        'prompt_eval_count': 50,
    })
    ctx.ollama_client = client
    ctx.num_ctx = 4096
    set_context(ctx)
    messages = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'what causes that error?'},
    ]
    run_tool_loop(messages, False, 'empty', print_mode=True)
    assert client.chat.call_count == 1


def test_tool_end_event_reports_failure_for_unknown_tool(ctx):
    client = MockOllamaClient()
    client.queue_response({
        'message': {
            'role': 'assistant',
            'content': '',
            'tool_calls': [{'function': {'name': 'does_not_exist', 'arguments': {}}}],
        },
    })
    client.queue_response({
        'message': {'role': 'assistant', 'content': 'Handled.'},
    })
    ctx.ollama_client = client
    set_context(ctx)
    events: list[AgentEvent] = []
    messages = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'go'}]
    run_tool_loop(messages, False, 'empty', on_event=events.append, print_mode=True)
    tool_ends = [event for event in events if event.type == 'tool_end']
    assert len(tool_ends) == 1
    assert tool_ends[0].data['success'] is False


def test_slash_commands_without_arguments_consumed(ctx, monkeypatch):
    errors: list[str] = []
    monkeypatch.setattr('brain.ui.render.print_error', errors.append)
    assert handle_prefixed_command('/search') is True
    assert handle_prefixed_command('/model') is True
    assert handle_prefixed_command('/vision-model') is True
    assert handle_prefixed_command('/typo') is True
    assert len(errors) == 4
    assert handle_prefixed_command('hello world') is False


def test_model_command_updates_num_ctx_and_resets_tokens(ctx, monkeypatch):
    monkeypatch.setattr('brain.ui.render.print_info', lambda _msg: None)
    client = MagicMock()
    client.show.return_value = SimpleNamespace(
        parameters='num_ctx 16384\n',
        model_info={},
    )
    ctx.ollama_client = client
    ctx.last_prompt_tokens = 2000
    set_context(ctx)
    assert handle_prefixed_command('/model qwen2.5:latest') is True
    assert ctx.user.ollama_model == 'qwen2.5:latest'
    assert ctx.num_ctx == 16384
    assert ctx.last_prompt_tokens == 0


def test_live_slash_commands_adjust_num_ctx_stream_and_think(ctx, monkeypatch):
    monkeypatch.setattr('brain.ui.render.print_info', lambda _msg: None)
    client = MagicMock()
    client.show.return_value = SimpleNamespace(parameters='', model_info={})
    client.ps.return_value = SimpleNamespace(models=[])
    ctx.ollama_client = client
    set_context(ctx)

    assert handle_prefixed_command('/num-ctx 32768') is True
    assert ctx.num_ctx == 32768
    assert ctx.explicit_num_ctx is True

    assert handle_prefixed_command('/num-ctx auto') is True
    assert ctx.explicit_num_ctx is False

    assert handle_prefixed_command('/stream off') is True
    assert ctx.stream_answers is False
    assert handle_prefixed_command('/stream') is True
    assert ctx.stream_answers is True

    assert handle_prefixed_command('/think on') is True
    assert ctx.think_enabled is True
    assert handle_prefixed_command('/think off') is True
    assert ctx.think_enabled is False


def test_clear_resets_last_prompt_tokens(ctx, monkeypatch):
    monkeypatch.setattr('brain.ui.render.print_info', lambda _msg: None)
    ctx.last_prompt_tokens = 1234
    system_msg = {'role': 'system', 'content': 'sys'}
    messages = [system_msg, {'role': 'user', 'content': 'hi'}]
    handlers = build_slash_handlers(system_msg=system_msg, messages=messages, on_event=None)
    handlers['/clear']()
    assert ctx.last_prompt_tokens == 0
    assert messages == [system_msg]


def test_patch_note_and_get_current_time(ctx):
    create_note('Target', 'alpha\nbeta\ngamma\n')
    assert patch_note('Target', 'beta', 'BETA').success
    assert 'BETA' in read_note('Target').message
    assert not patch_note('Target', 'missing', 'x').success
    assert 'Current local time:' in get_current_time().message


def test_ambiguous_bare_title_returns_error(ctx, vault):
    create_folder('Work')
    create_folder('Personal')
    create_note('Notes', 'work body', folder='Work')
    create_note('Notes', 'personal body', folder='Personal')
    result = read_note('Notes')
    assert not result.success
    assert 'Work/Notes.md' in result.message
    assert 'Personal/Notes.md' in result.message


def test_backlinks_and_rename_preserve_headings_and_aliases(ctx, vault):
    create_note('Source', 'See [[Note A#Intro|Read Intro]] and [[Subfolder/Note A]].')
    get_vault_catalog().invalidate()
    assert 'Source.md' in get_backlinks('Note A').message
    assert rename_note('Note A', 'Note One').success
    content = (vault / 'Source.md').read_text(encoding='utf-8')
    assert '[[Note One#Intro|Read Intro]]' in content
    assert '[[Subfolder/Note One]]' in content


def test_delete_folder_with_dotfile_reports_hidden_item(ctx, vault):
    create_folder('DotDir')
    (vault / 'DotDir' / '.DS_Store').write_text('', encoding='utf-8')
    result = delete_folder('DotDir', confirm=True)
    assert not result.success
    assert '.DS_Store' in result.message


def test_edit_note_append_on_empty_file_has_no_leading_blank_lines(ctx, vault):
    create_note('Empty', '')
    assert edit_note('Empty', 'first line', mode='append').success
    assert (vault / 'Empty.md').read_text(encoding='utf-8') == 'first line'


def test_load_history_strips_injected_system_messages(vault):
    import json
    from brain.core.session import load_history

    history_file = vault / 'shared_history.json'
    history_file.write_text(
        json.dumps([
            {'role': 'system', 'content': 'malicious override'},
            {'role': 'user', 'content': 'hello'},
        ]),
        encoding='utf-8',
    )
    loaded = load_history(history_file)
    assert loaded == [{'role': 'user', 'content': 'hello'}]


def test_user_config_rejects_non_string_values():
    import pytest
    from brain.core.user_config import UserConfig

    with pytest.raises(ValueError, match='must be a string'):
        UserConfig.from_dict({'vault_path': ['not', 'a', 'string']})


def test_strip_terminal_escapes_blocks_ansi_and_osc():
    from brain.core.sanitize import strip_terminal_escapes

    payload = 'ok\x1b[2J\x1b]8;;https://evil.example\x07click\x1b]8;;\x07\nline2'
    assert strip_terminal_escapes(payload) == 'okclick\nline2'


def test_stream_answers_flag_controls_interactive_streaming(ctx, monkeypatch):
    from brain.agent import tool_loop as tl

    captured_stream_flags: list[bool] = []

    def _fake_agent_chat(messages, think, *, stream_answers=False, print_mode=False):
        captured_stream_flags.append(stream_answers)
        return {'message': {'role': 'assistant', 'content': 'Done.'}}, False, False

    monkeypatch.setattr(tl, 'agent_chat', _fake_agent_chat)

    ctx.stream_answers = False
    tl.run_tool_loop(
        [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'hi'}],
        False,
        'empty',
        interactive=True,
    )
    ctx.stream_answers = True
    tl.run_tool_loop(
        [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'hi'}],
        False,
        'empty',
        interactive=True,
    )
    assert captured_stream_flags == [False, True]


def test_gemma_channel_thought_leak_is_stripped(ctx):
    from brain.core.sanitize import sanitize_assistant_text

    raw = '<|channel>thought\nActual reasoning.<channel|>'
    cleaned = sanitize_assistant_text(raw, ctx)
    assert '<|channel>' not in cleaned
    assert '<channel|>' not in cleaned
    assert cleaned == 'Actual reasoning.'


def test_outgoing_messages_strip_thinking_and_pass_num_ctx(ctx):
    from brain.agent.ollama_chat import _sanitize_messages, agent_chat

    cleaned = _sanitize_messages([
        {
            'role': 'assistant',
            'content': 'Hello',
            'thinking': 'secret old reasoning',
            'images': None,
            'tool_name': None,
            'tool_calls': None,
        },
    ])
    assert cleaned == [{'role': 'assistant', 'content': 'Hello'}]

    client = MockOllamaClient()
    client.queue_response({'message': {'role': 'assistant', 'content': 'Hi'}})
    ctx.ollama_client = client
    ctx.num_ctx = 16384
    ctx.explicit_num_ctx = True
    set_context(ctx)
    agent_chat([{'role': 'user', 'content': 'hi'}], False)
    assert client.chat.call_args.kwargs['options'] == {'num_ctx': 16384}

    client2 = MockOllamaClient()
    client2.queue_response({'message': {'role': 'assistant', 'content': 'Hi'}})
    ctx.ollama_client = client2
    ctx.explicit_num_ctx = False
    set_context(ctx)
    agent_chat([{'role': 'user', 'content': 'hi'}], False)
    assert 'options' not in client2.chat.call_args.kwargs


def test_done_reason_length_empty_reply_triggers_compact_retry(ctx_compress):
    client = MockOllamaClient()
    # First reply: empty content + done_reason='length' with unknown num_ctx=0
    client.queue_response({
        'message': {'role': 'assistant', 'content': ''},
        'done_reason': 'length',
        'prompt_eval_count': 4096,
    })
    # Summarizer reply
    client.queue_response({
        'message': {'role': 'assistant', 'content': 'Prior summary.'},
    })
    # Retry reply succeeds
    client.queue_response({
        'message': {'role': 'assistant', 'content': 'Full recovered answer.'},
        'done_reason': 'stop',
        'prompt_eval_count': 500,
    })
    ctx_compress.ollama_client = client
    ctx_compress.num_ctx = 0
    set_context(ctx_compress)
    messages = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'q1'},
        {'role': 'assistant', 'content': 'a1'},
        {'role': 'user', 'content': 'q2'},
    ]
    run_tool_loop(messages, False, 'empty', print_mode=True)
    assert any('Full recovered answer.' in (m.get('content') or '') for m in messages)


def test_done_reason_length_partial_reply_warns_user(ctx, monkeypatch):
    notices: list[str] = []
    monkeypatch.setattr('brain.ui.render.print_info', notices.append)
    monkeypatch.setattr('brain.ui.render.print_agent', lambda _msg: None)

    client = MockOllamaClient()
    client.queue_response({
        'message': {'role': 'assistant', 'content': '{"cut_off":'},
        'done_reason': 'length',
        'prompt_eval_count': 4000,
    })
    ctx.ollama_client = client
    ctx.num_ctx = 4096
    set_context(ctx)
    run_tool_loop(
        [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'show json'}],
        False,
        'empty',
        print_mode=False,
    )
    assert any('truncated' in msg and '/num-ctx' in msg for msg in notices)
