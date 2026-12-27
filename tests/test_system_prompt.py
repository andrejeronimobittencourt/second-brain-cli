"""Tests for brain.core.system_prompt and system_context."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from brain.core.system_context import system_context_footer
from brain.core.system_prompt import build_system_prompt
from brain.core.user_config import UserConfig


class TestSystemContextFooter:
    def test_includes_date_and_vault(self, vault: Path):
        fixed = datetime(2026, 6, 14, 15, 30, 45, tzinfo=timezone.utc)
        later = datetime(2026, 6, 14, 23, 59, 59, tzinfo=timezone.utc)
        footer_a = system_context_footer(vault_path=vault, now=fixed)
        footer_b = system_context_footer(vault_path=vault, now=later)
        assert 'Current local date: 2026-06-14' in footer_a
        assert footer_a == footer_b
        assert 'Vault root:' in footer_a
        assert vault.as_posix() in footer_a.replace('\\', '/')


class TestBuildSystemPrompt:
    def test_footer_always_last(self, vault: Path):
        user = UserConfig(
            system_prompt='Custom base.',
            vault_instructions='Extra vault rules.',
        )
        prompt = build_system_prompt(user=user, vault_path=vault)
        assert prompt.startswith('Custom base.')
        assert 'Extra vault rules.' in prompt
        assert prompt.rstrip().endswith(vault.resolve().as_posix().replace('\\', '/'))

    def test_default_includes_footer(self, vault: Path):
        user = UserConfig()
        prompt = build_system_prompt(user=user, vault_path=vault)
        assert 'Current local date:' in prompt
        assert 'autonomous assistant' in prompt
