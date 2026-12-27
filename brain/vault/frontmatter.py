"""Shared YAML frontmatter and inline tag parsing helpers."""

from __future__ import annotations

import re
from typing import Any

try:
    import yaml

    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

# Matches a YAML frontmatter block at the start of a note, including LF/CRLF
# and closing '---' at end-of-file without a trailing newline.
_FRONTMATTER_RE = re.compile(
    r'\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)',
    re.DOTALL,
)
_EMPTY_FRONTMATTER_RE = re.compile(
    r'\A---[ \t]*\r?\n---[ \t]*(?:\r?\n|\Z)',
)
_FENCED_CODE_RE = re.compile(r'```.*?```', re.DOTALL)
_INLINE_CODE_RE = re.compile(r'`[^`\n]*`')
# Obsidian-style inline tag: preceded by start-of-string or whitespace,
# starts with # followed by a non-digit tag character (avoids hex/issue refs).
_INLINE_TAG_RE = re.compile(
    r'(?:^|[\s(])#([A-Za-z_][A-Za-z0-9_/-]*)',
    re.MULTILINE,
)


def parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """
    Split optional YAML frontmatter from note body.

    Returns ``(metadata_dict, body)``. Always returns a plain dict for metadata
    (empty dict when YAML is absent, unavailable, invalid, or non-mapping).
    """
    # YAML: YAML Ain't Markup Language — structured key-value metadata header.
    if not content.startswith('---'):
        return {}, content

    empty_match = _EMPTY_FRONTMATTER_RE.match(content)
    if empty_match:
        return {}, content[empty_match.end():]

    match = _FRONTMATTER_RE.match(content)
    if not match:
        return {}, content

    body = content[match.end():]
    if not YAML_AVAILABLE:
        return {}, content

    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}, body
    if not isinstance(parsed, dict):
        return {}, body
    return parsed, body


def serialize_frontmatter(metadata: dict[str, Any], body: str) -> str:
    """Render *metadata* as YAML frontmatter followed by *body*."""
    if not metadata:
        return body
    if not YAML_AVAILABLE:
        raise RuntimeError('PyYAML is required to serialize frontmatter.')
    dumped = yaml.dump(
        metadata,
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
    ).strip()
    return f'---\n{dumped}\n---\n\n{body}'


def normalize_tag(tag: str) -> str:
    """Strip whitespace and leading ``#`` and lowercase a tag name."""
    return tag.strip().lstrip('#').lower()


def extract_note_tags(content: str) -> set[str]:
    """
    Collect normalized lowercase tags from both YAML frontmatter and inline
    ``#tags`` in note prose (ignoring fenced/inline code).
    """
    tags: set[str] = set()
    metadata, body = parse_frontmatter(content)

    frontmatter_tags = metadata.get('tags')
    if isinstance(frontmatter_tags, str):
        for item in frontmatter_tags.split(','):
            normalized = normalize_tag(item)
            if normalized:
                tags.add(normalized)
    elif isinstance(frontmatter_tags, list):
        for item in frontmatter_tags:
            if isinstance(item, str):
                normalized = normalize_tag(item)
                if normalized:
                    tags.add(normalized)

    prose = _FENCED_CODE_RE.sub('', body)
    prose = _INLINE_CODE_RE.sub('', prose)
    for match in _INLINE_TAG_RE.finditer(prose):
        normalized = normalize_tag(match.group(1))
        if normalized:
            tags.add(normalized)

    return tags
