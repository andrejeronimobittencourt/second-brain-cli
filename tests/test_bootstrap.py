"""Tests for brain.core.bootstrap model context length, overrides, and listing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from brain.core.bootstrap import (
    _extract_local_model_names,
    apply_user_overrides_to_defaults,
    fetch_model_context_length,
)
from brain.core.defaults import APP_DEFAULTS
from brain.core.user_config import UserConfig


class TestFetchModelContextLength:
    def test_explicit_configured_num_ctx_wins(self):
        client = MagicMock()
        assert fetch_model_context_length(client, 'gemma4:latest', configured_num_ctx=32768) == 32768
        client.show.assert_not_called()

    def test_reads_num_ctx_from_parameters_string(self):
        client = MagicMock()
        client.show.return_value = SimpleNamespace(
            parameters='temperature 0.7\nnum_ctx 16384\n',
            model_info={},
        )
        assert fetch_model_context_length(client, 'custom:latest') == 16384

    def test_reads_num_ctx_from_parameters_dict(self):
        client = MagicMock()
        client.show.return_value = {'parameters': {'num_ctx': 8192}, 'model_info': {}}
        assert fetch_model_context_length(client, 'custom:latest') == 8192

    def test_reads_active_context_from_ps(self):
        client = MagicMock()
        client.show.return_value = SimpleNamespace(parameters='', model_info={'gemma4.context_length': 131072})
        client.ps.return_value = SimpleNamespace(
            models=[SimpleNamespace(model='gemma4:latest', context_length=8192)],
        )
        assert fetch_model_context_length(client, 'gemma4:latest') == 8192

    def test_does_not_substitute_arch_max_when_runtime_unknown(self, monkeypatch):
        monkeypatch.delenv('OLLAMA_CONTEXT_LENGTH', raising=False)
        client = MagicMock()
        client.show.return_value = SimpleNamespace(
            parameters='',
            model_info={'gemma4.context_length': 131072},
        )
        client.ps.return_value = SimpleNamespace(models=[])
        assert fetch_model_context_length(client, 'gemma4:latest') == 0

    def test_reads_ollama_context_length_env(self, monkeypatch):
        monkeypatch.setenv('OLLAMA_CONTEXT_LENGTH', '24576')
        client = MagicMock()
        client.show.return_value = SimpleNamespace(parameters='', model_info={})
        client.ps.return_value = SimpleNamespace(models=[])
        assert fetch_model_context_length(client, 'gemma4:latest') == 24576


class TestApplyUserOverrides:
    def test_applies_non_zero_tuning_overrides(self):
        user = UserConfig.from_dict({
            'max_context_messages': 80,
            'max_tool_rounds': 25,
            'context_fill_ratio': 0.85,
            'stream_answers': False,
        })
        tuned = apply_user_overrides_to_defaults(APP_DEFAULTS, user)
        assert tuned.limits.max_context_messages == 80
        assert tuned.limits.max_tool_rounds == 25
        assert tuned.context_compression.context_fill_ratio == 0.85
        assert tuned.repl.stream_answers is False


class TestExtractLocalModelNames:
    def test_handles_sdk_object(self):
        model_list = SimpleNamespace(models=[SimpleNamespace(model='gemma4:latest')])
        assert _extract_local_model_names(model_list) == {'gemma4:latest'}

    def test_handles_dict_response(self):
        model_list = {'models': [{'model': 'qwen2.5:latest'}, {'name': 'mistral:latest'}]}
        assert _extract_local_model_names(model_list) == {'qwen2.5:latest', 'mistral:latest'}
