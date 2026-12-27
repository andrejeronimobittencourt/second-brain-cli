"""Tests for brain.core.bootstrap model context length and listing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from brain.core.bootstrap import _extract_local_model_names, fetch_model_context_length


class TestFetchModelContextLength:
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

    def test_reads_architecture_context_length_keys(self):
        for key in ('gemma4.context_length', 'qwen2.context_length', 'llama.context_length', 'context_length'):
            client = MagicMock()
            client.show.return_value = SimpleNamespace(
                parameters='',
                model_info={key: 32768},
            )
            assert fetch_model_context_length(client, 'model:latest') == 32768


class TestExtractLocalModelNames:
    def test_handles_sdk_object(self):
        model_list = SimpleNamespace(models=[SimpleNamespace(model='gemma4:latest')])
        assert _extract_local_model_names(model_list) == {'gemma4:latest'}

    def test_handles_dict_response(self):
        model_list = {'models': [{'model': 'qwen2.5:latest'}, {'name': 'mistral:latest'}]}
        assert _extract_local_model_names(model_list) == {'qwen2.5:latest', 'mistral:latest'}
