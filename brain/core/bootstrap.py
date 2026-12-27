"""
Compose ``UserConfig`` + ``AppDefaults`` into ``ApplicationContext`` and display port.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ollama import Client

from brain.core.context import ApplicationContext, set_context
from brain.core.defaults import APP_DEFAULTS, AppDefaults
from brain.core.logging_setup import configure_logging
from brain.core.session import resolve_history_path
from brain.core.user_config import UserConfig, load_user_config_file
from brain.repl.display_port import PlainTtyDisplayPort, RichConsoleDisplayPort

try:
    from rich.console import Console
    from rich.theme import Theme

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


def _ps_runtime_context_length(client: Any, model: str) -> int:
    """Inspect Ollama ``/api/ps`` for the active context length of a loaded model."""
    ps_fn = getattr(client, 'ps', None)
    if not callable(ps_fn):
        return 0
    try:
        running = ps_fn()
    except Exception:
        return 0
    entries = running.get('models') if isinstance(running, dict) else getattr(running, 'models', None)
    if not entries:
        return 0
    target_short = model.split(':')[0]
    for entry in entries:
        if isinstance(entry, dict):
            name = entry.get('model') or entry.get('name') or ''
            ctx_len = entry.get('context_length')
        else:
            name = getattr(entry, 'model', None) or getattr(entry, 'name', None) or ''
            ctx_len = getattr(entry, 'context_length', None)
        if name == model or (isinstance(name, str) and name.split(':')[0] == target_short):
            if ctx_len is not None:
                try:
                    value = int(ctx_len)
                    if value > 0:
                        return value
                except (TypeError, ValueError):
                    pass
    return 0


def fetch_model_context_length(
    client: Any,
    model: str,
    *,
    configured_num_ctx: int = 0,
) -> int:
    """
    Return the effective runtime context-window size for *model*.

    Checks in order:
    1. Explicit ``configured_num_ctx`` (from user JSON, ``--num-ctx``, or ``/num-ctx``).
    2. Explicit ``num_ctx`` in the model's Modelfile ``parameters``.
    3. Active ``context_length`` reported by Ollama ``/api/ps`` if loaded.
    4. ``OLLAMA_CONTEXT_LENGTH`` environment variable.

    Returns ``0`` when the runtime allocation is unknown (never substitutes the
    architecture max from ``model_info``, which may far exceed Ollama's default).
    """
    if configured_num_ctx > 0:
        return configured_num_ctx

    try:
        info = client.show(model)
    except Exception:
        info = None

    if info is not None:
        params = info.get('parameters') if isinstance(info, dict) else getattr(info, 'parameters', None)
        if isinstance(params, str):
            match = re.search(r'(?m)^\s*num_ctx\s+(\d+)', params)
            if match:
                return int(match.group(1))
        elif isinstance(params, dict):
            raw_value = params.get('num_ctx')
            if raw_value is not None:
                try:
                    return int(raw_value)
                except (TypeError, ValueError):
                    pass

    ps_ctx = _ps_runtime_context_length(client, model)
    if ps_ctx > 0:
        return ps_ctx

    env_ctx = os.environ.get('OLLAMA_CONTEXT_LENGTH', '').strip()
    if env_ctx.isdigit() and int(env_ctx) > 0:
        return int(env_ctx)

    return 0


def apply_user_overrides_to_defaults(defaults: AppDefaults, user: UserConfig) -> AppDefaults:
    """Return a copy of *defaults* with any non-zero tuning overrides from *user*."""
    limit_updates: dict[str, Any] = {}
    if user.max_context_messages > 0:
        limit_updates['max_context_messages'] = user.max_context_messages
    if user.max_tool_rounds > 0:
        limit_updates['max_tool_rounds'] = user.max_tool_rounds
    if user.max_tool_result_bytes > 0:
        limit_updates['max_tool_result_bytes'] = user.max_tool_result_bytes
    if user.max_tool_result_lines > 0:
        limit_updates['max_tool_result_lines'] = user.max_tool_result_lines
    if user.vision_timeout_seconds > 0:
        limit_updates['vision_timeout_seconds'] = user.vision_timeout_seconds

    updates: dict[str, Any] = {}
    if limit_updates:
        updates['limits'] = replace(defaults.limits, **limit_updates)
    if user.context_fill_ratio > 0.0:
        updates['context_compression'] = replace(
            defaults.context_compression,
            context_fill_ratio=user.context_fill_ratio,
        )
    if user.stream_answers is not None:
        updates['repl'] = replace(defaults.repl, stream_answers=user.stream_answers)

    return replace(defaults, **updates) if updates else defaults


def _extract_local_model_names(model_list: Any) -> set[str]:
    """Read local model tags from either an Ollama SDK response or a dict."""
    if isinstance(model_list, dict):
        entries = model_list.get('models') or []
    else:
        entries = getattr(model_list, 'models', None) or []

    names: set[str] = set()
    for entry in entries:
        if isinstance(entry, dict):
            name = entry.get('model') or entry.get('name')
        else:
            name = getattr(entry, 'model', None) or getattr(entry, 'name', None)
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _discover_user_config(
    explicit: Path | None,
    script_dir: Path,
) -> tuple[Path | None, UserConfig]:
    """Pick first existing user JSON and load it, else defaults."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_path = os.environ.get('SECOND_BRAIN_USER_CONFIG', '').strip()
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.append(script_dir / 'second_brain_user.json')

    for path in candidates:
        if path.is_file():
            return path, load_user_config_file(path)
    return None, UserConfig()


def _warn_if_remote_cleartext_host(host: str) -> None:
    """Warn if Ollama traffic would cross a non-loopback network unencrypted."""
    parsed = urlparse(host)
    hostname = (parsed.hostname or '').lower()
    if parsed.scheme == 'http' and hostname not in {'', '127.0.0.1', 'localhost', '::1'}:
        print(
            f'Warning: ollama_host {host!r} uses unencrypted HTTP to a non-local host.',
            file=sys.stderr,
        )


def _init_console(ctx: ApplicationContext) -> None:
    if not RICH_AVAILABLE:
        return
    theme = dict(ctx.defaults.ui.rich_theme)
    ctx.console = Console(
        theme=Theme(theme),
        highlight=True,
        soft_wrap=ctx.defaults.terminal.rich_soft_wrap,
    )


def bootstrap(
    config_file: Path | None,
    script_dir: Path,
    *,
    cli_host: str = '',
    cli_model: str = '',
    cli_num_ctx: int | None = None,
    session_name: str = '',
) -> ApplicationContext:
    """
    Load user JSON (optional), apply CLI overrides, build ``ApplicationContext``.

    ``config_file`` — if set, must exist (caller validates).
    """
    _loaded_path, user = _discover_user_config(config_file, script_dir)
    user = user.merged_with_cli(
        host=cli_host or None,
        model=cli_model or None,
        num_ctx=cli_num_ctx,
    )
    configure_logging(user.log_level, user.log_file)

    defaults = apply_user_overrides_to_defaults(APP_DEFAULTS, user)
    vault_str = user.vault_path.strip()
    vault_path_defaulted = not vault_str
    vault_path = Path(vault_str).expanduser().resolve() if vault_str else script_dir.resolve()
    history_path = resolve_history_path(
        vault_path,
        user.history_filename or '.agent_history.json',
        session_name,
    )

    _warn_if_remote_cleartext_host(user.ollama_host)
    client = Client(host=user.ollama_host)

    try:
        model_list = client.list()
        local_names = _extract_local_model_names(model_list)
        if local_names and user.ollama_model not in local_names:
            short_names = {name.split(':')[0] for name in local_names}
            if user.ollama_model.split(':')[0] not in short_names:
                print(
                    f"Warning: Model '{user.ollama_model}' not found locally. "
                    f'Available: {", ".join(sorted(local_names))}. '
                    'Ollama may pull it on first use.',
                    file=sys.stderr,
                )
    except Exception as exc:
        print(
            f"Cannot reach Ollama at {user.ollama_host}: {exc}\n"
            "Is 'ollama serve' running?",
            file=sys.stderr,
        )
        sys.exit(1)

    explicit_num_ctx = user.ollama_num_ctx > 0
    num_ctx = fetch_model_context_length(
        client,
        user.ollama_model,
        configured_num_ctx=user.ollama_num_ctx,
    )
    channel_leak = re.compile(defaults.model.channel_leak_regex, re.IGNORECASE)

    ctx = ApplicationContext(
        user=user,
        defaults=defaults,
        vault_path=vault_path,
        history_path=history_path,
        ollama_client=client,
        latex_pairs=defaults.latex_symbol_pairs,
        channel_leak=channel_leak,
        vault_path_defaulted=vault_path_defaulted,
        num_ctx=num_ctx,
        explicit_num_ctx=explicit_num_ctx,
        stream_answers=defaults.repl.stream_answers,
        display=PlainTtyDisplayPort(),
    )
    _init_console(ctx)
    if ctx.console is not None:
        ctx.display = RichConsoleDisplayPort(ctx.console)
    set_context(ctx)
    return ctx
