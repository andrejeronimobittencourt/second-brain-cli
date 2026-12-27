"""
User / environment-specific settings loaded from JSON only.

Covers vault/Ollama connection, optional prompt overrides, and optional runtime
tuning overrides (0 / None means fall back to built-in ``AppDefaults``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

_NON_NEGATIVE_INT_FIELDS = frozenset({
    'ollama_num_ctx',
    'max_context_messages',
    'max_tool_rounds',
    'max_tool_result_bytes',
    'max_tool_result_lines',
    'vision_timeout_seconds',
})
_RATIO_FLOAT_FIELDS = frozenset({'context_fill_ratio'})
_OPTIONAL_BOOL_FIELDS = frozenset({'stream_answers'})


@dataclass
class UserConfig:
    """Fields map 1:1 to ``second_brain_user.json`` keys."""

    vault_path: str = ''
    ollama_host: str = 'http://127.0.0.1:11434'
    ollama_model: str = 'gemma4:latest'
    ollama_vision_model: str = ''
    # 0 = use Ollama server / Modelfile default without overriding options.num_ctx.
    ollama_num_ctx: int = 0
    history_filename: str = '.agent_history.json'
    note_encoding: str = 'utf-8'
    system_prompt: str = ''
    vault_instructions: str = ''
    log_level: str = ''
    log_file: str = ''
    # Optional runtime tuning overrides (0 / 0.0 / None = use AppDefaults).
    max_context_messages: int = 0
    max_tool_rounds: int = 0
    max_tool_result_bytes: int = 0
    max_tool_result_lines: int = 0
    context_fill_ratio: float = 0.0
    vision_timeout_seconds: int = 0
    stream_answers: bool | None = None

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> UserConfig:
        """Build from a JSON object, ignoring unknown keys and ``_`` comments."""
        allowed = {field_info.name for field_info in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in config_dict.items():
            if key.startswith('_') or key not in allowed:
                continue
            if key in _NON_NEGATIVE_INT_FIELDS:
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise ValueError(f'User config key {key!r} must be a non-negative integer.')
            elif key in _RATIO_FLOAT_FIELDS:
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not (0.0 <= float(value) <= 1.0)
                ):
                    raise ValueError(
                        f'User config key {key!r} must be a number between 0.0 and 1.0.',
                    )
                value = float(value)
            elif key in _OPTIONAL_BOOL_FIELDS:
                if value is not None and not isinstance(value, bool):
                    raise ValueError(f'User config key {key!r} must be a boolean or null.')
            elif not isinstance(value, str):
                raise ValueError(f'User config key {key!r} must be a string.')
            kwargs[key] = value
        return cls(**kwargs)

    def merged_with_cli(
        self,
        *,
        host: str | None = None,
        model: str | None = None,
        num_ctx: int | None = None,
    ) -> UserConfig:
        """Return a copy with non-empty CLI overrides applied (one-shot)."""
        overrides: dict[str, Any] = {}
        if host and host.strip():
            overrides['ollama_host'] = host.strip()
        if model and model.strip():
            overrides['ollama_model'] = model.strip()
        if num_ctx is not None and num_ctx >= 0:
            overrides['ollama_num_ctx'] = num_ctx
        return replace(self, **overrides)


def load_user_config_file(path: Path) -> UserConfig:
    """Parse JSON file into ``UserConfig``."""
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('User config root must be a JSON object')
    return UserConfig.from_dict(raw)
