"""Assistant output cleanup — uses ``AppDefaults`` + ``ApplicationContext``."""

from __future__ import annotations

import re

from brain.core.context import ApplicationContext
from brain.core.defaults import AppDefaults

# Match inline $...$ without leading/trailing whitespace inside the delimiters.
_INLINE_MATH_DOLLAR = re.compile(r'(?<![\\$\w])\$(?!\s)(?P<body>[^$\n]+?)(?<!\s)\$(?![\w$])')
_TEXT_BRACE = re.compile(r'\\text\{([^}]*)\}')
_LATEX_COMMAND = re.compile(r'\\[A-Za-z]+')
_MATH_OPERATORS = re.compile(r'[\^_=+\-*/<>]|\\[A-Za-z]+')
_CURRENCY_ONLY = re.compile(r'^\s*\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*$')

# Model "thinking" often includes scaffold the UI must not show (meta headers,
# numbered analysis steps with bold verbs, draft/checklist tails).
_THINKING_META_HEADER = re.compile(
    r"^(?:here(?:'s| is) a )?thinking process:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_THINKING_SCAFFOLD_HEADER = re.compile(
    r"(?:"
    r"here(?:'s| is) a (?:step-by-step )?(?:analysis|reasoning)(?:\s+for|\s+to|\s*:)?"
    r"|step-by-step(?:\s+(?:analysis|reasoning|process))?\s*:?"
    r")\s*$",
    re.IGNORECASE,
)
_BOLD_SCAFFOLD_STEP = re.compile(
    r'^\s*(?:\d+[.)]\s+|[-*•]\s+)?\*\*(?:Analyze|Identify|Formulate|Determine|Check|'
    r'Verify|Evaluate|Plan|Consider|Review|Parse|Extract|Search|Select|Confirm|'
    r'Generate|Draft|Output|Final|Calculate|Compute|Summarize|Respond|Provide|'
    r'List|Self-Correction)\b',
    re.IGNORECASE,
)
_NUMBERED_SCAFFOLD_VERB = re.compile(
    r'^\s*\d+[.)]\s+(?:Analyze|Identify|Formulate|Determine|Check|Verify|Evaluate|'
    r'Plan|Consider|Review|Parse|Extract|Search|Select|Confirm|Generate|Draft|Output|'
    r'Calculate|Compute|Summarize|Respond|Provide|List)\b',
    re.IGNORECASE,
)
_META_TAIL_LINE = re.compile(
    r'^(?:draft:|check against|verify constraints|format output|'
    r'generate response|output generation|final output generation)',
    re.IGNORECASE,
)
_STREAMING_STEP_PREFIX = re.compile(r'^\s*(?:\d+[.)]\s*|[-*•]\s+)\*\*')
_FINAL_DRAFT_TAIL = re.compile(r'matches the draft\.?\s*✅?\s*$', re.IGNORECASE)

# VS16: Variation Selector-16 (U+FE0F) — forces emoji presentation on a glyph.
# Rich cell width and some terminals disagree on VS16 width, causing drifted borders.
_VS16_EMOJI_PRESENTATION = '\uFE0F'

# Strip ANSI CSI/OSC/DCS escape sequences and unsafe C0/C1 control chars
# (keeps \n and \t) to block terminal escape injection from untrusted text.
_TERMINAL_ESCAPE_RE = re.compile(
    r'\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])'
    r'|[\x00-\x08\x0b-\x1a\x1c-\x1f\x7f-\x9f]',
)


def strip_terminal_escapes(text: str) -> str:
    """Remove ANSI escape sequences and control characters (preserving ``\\n``/``\\t``)."""
    if not text:
        return text
    return _TERMINAL_ESCAPE_RE.sub('', text)


def _strip_emoji_presentation_vs16(text: str) -> str:
    """Drop VS16 so prewrap / Rich panels match common TTY display width."""
    return text.replace(_VS16_EMOJI_PRESENTATION, '')


def normalize_markdown_rulers(text: str, defaults: AppDefaults) -> str:
    """Collapse over-long horizontal rule lines so Rich panels stay aligned."""
    lines_out: list[str] = []
    min_repeated = defaults.markdown.ruler_min_repeated_chars
    charset = frozenset(defaults.markdown.ruler_charset_chars)
    for line in text.splitlines():
        stripped = line.strip()
        if len(stripped) >= min_repeated and set(stripped) <= charset:
            lines_out.append('---')
        else:
            lines_out.append(line)
    return '\n'.join(lines_out)


def _looks_like_latex_math(body: str) -> bool:
    """Return True when *body* between ``$...$`` looks like math rather than currency."""
    stripped = body.strip()
    if not stripped or _CURRENCY_ONLY.match(stripped):
        return False
    if _LATEX_COMMAND.search(stripped):
        return True
    if any(ch in stripped for ch in ('^', '_', '=', '{', '}')):
        return True
    return False


def _latex_body_to_unicode(body: str, latex_pairs: tuple[tuple[str, str], ...]) -> str:
    cleaned = body.strip()
    cleaned = _TEXT_BRACE.sub(r'\1', cleaned)
    for command, symbol in latex_pairs:
        cleaned = cleaned.replace(command, symbol)
    return cleaned.strip()


def approximate_latex_display(text: str, latex_pairs: tuple[tuple[str, str], ...]) -> str:
    """Replace inline LaTeX ``$...$`` expressions with Unicode approximations."""

    def _replace(match: re.Match[str]) -> str:
        raw_body = match.group('body')
        if not _looks_like_latex_math(raw_body):
            return match.group(0)
        converted = _latex_body_to_unicode(raw_body, latex_pairs)
        return converted if converted else match.group(0)

    return _INLINE_MATH_DOLLAR.sub(_replace, text)


def _is_markdown_table_line(stripped: str) -> bool:
    """True for GFM-style table rows (including ``| --- |`` separators)."""
    # GFM: GitHub Flavored Markdown — Markdown dialect with tables and fenced code.
    return stripped.startswith('|') and stripped.count('|') >= 2


def _is_fence_delimiter_line(stripped: str) -> bool:
    return stripped.startswith('```')


def _fence_depth_before_each_line(lines: list[str]) -> list[int]:
    """``depth_before[index]`` is fence nesting (0 or 1) before ``lines[index]``."""
    depth = 0
    depths: list[int] = []
    for line in lines:
        depths.append(depth)
        if _is_fence_delimiter_line(line.lstrip()):
            depth ^= 1
    return depths


def _join_prewrap_segments(
    source_lines: list[str],
    depth_before: list[int],
) -> str:
    """
    Rejoin source lines with appropriate line breaks for Rich Markdown.

    Outside fenced code and tables, consecutive non-empty lines use a GFM hard
    break (two trailing spaces + newline). Inside code fences or table rows,
    plain newlines are preserved. Blank source lines become paragraph breaks.
    """
    if not source_lines:
        return ''
    parts: list[str] = []
    start_index = 0
    while start_index < len(source_lines) and source_lines[start_index] == '':
        start_index += 1
    if start_index > 0:
        parts.append('\n\n')
    if start_index >= len(source_lines):
        return ''.join(parts)
    parts.append(source_lines[start_index])
    for index in range(start_index + 1, len(source_lines)):
        if source_lines[index] == '':
            if source_lines[index - 1] != '':
                parts.append('\n\n')
            continue
        prev_stripped = source_lines[index - 1].lstrip()
        curr_stripped = source_lines[index].lstrip()
        if source_lines[index - 1] == '':
            separator = ''
        elif (
            depth_before[index - 1] == 1
            or depth_before[index] == 1
            or _is_fence_delimiter_line(prev_stripped)
            or _is_fence_delimiter_line(curr_stripped)
            or _is_markdown_table_line(prev_stripped)
            or _is_markdown_table_line(curr_stripped)
        ):
            separator = '\n'
        else:
            separator = '  \n'
        parts.append(separator)
        parts.append(source_lines[index])
    return ''.join(parts)


def prewrap_for_terminal(
    text: str,
    inner_width: int = 0,
    defaults: AppDefaults | None = None,
) -> str:
    """
    Normalize line-join separators before Rich renders text or Markdown.

    ``inner_width`` and ``defaults`` are accepted for caller compatibility;
    actual line wrapping is performed by Rich ``Constrain(Markdown, width=...)``.
    """
    _ = inner_width
    _ = defaults
    source_lines = text.split('\n')
    depth_before = _fence_depth_before_each_line(source_lines)
    return _join_prewrap_segments(source_lines, depth_before)


def sanitize_assistant_text(text: str, ctx: ApplicationContext) -> str:
    """Strip terminal escapes, channel leaks, dedupe paragraphs, approximate LaTeX."""
    if not text:
        return text
    text = strip_terminal_escapes(text)
    text = _strip_emoji_presentation_vs16(text)
    text = normalize_markdown_rulers(text, ctx.defaults)
    text = ctx.channel_leak.sub('\n\n', text)
    chunks = re.split(r'\n{2,}', text.strip())
    deduped: list[str] = []
    previous_key = ''
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        key = re.sub(r'\s+', ' ', chunk)
        if key == previous_key:
            continue
        deduped.append(chunk)
        previous_key = key
    joined = '\n\n'.join(deduped)
    return approximate_latex_display(joined, ctx.latex_pairs)


def _is_scaffold_header_line(line: str) -> bool:
    """True for meta lines that introduce internal reasoning scaffold."""
    stripped = line.strip()
    if not stripped:
        return False
    return bool(
        _THINKING_META_HEADER.match(stripped)
        or _THINKING_SCAFFOLD_HEADER.match(stripped)
    )


def _is_scaffold_step_line(line: str) -> bool:
    """True when a line matches explicit model scaffold (not plain bulleted reasoning)."""
    stripped = line.strip()
    if not stripped:
        return False
    return bool(
        _is_scaffold_header_line(stripped)
        or _BOLD_SCAFFOLD_STEP.match(stripped)
        or _NUMBERED_SCAFFOLD_VERB.match(stripped)
    )


def _strip_scaffold_lines(text: str) -> str:
    """Remove meta/scaffold lines while keeping substantive prose and plain bullets."""
    kept: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _is_scaffold_step_line(line) or _META_TAIL_LINE.match(line):
            continue
        kept.append(raw_line.rstrip())
    return '\n'.join(kept).strip()


def _is_scaffold_paragraph(paragraph: str) -> bool:
    """True when every non-empty line in *paragraph* is explicit scaffold."""
    lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
    return bool(lines) and all(_is_scaffold_step_line(line) for line in lines)


def _is_meta_tail_paragraph(paragraph: str) -> bool:
    """True for internal checklist / draft lines, not user-facing reasoning."""
    first_line = paragraph.strip().split('\n', 1)[0].strip()
    return bool(_META_TAIL_LINE.match(first_line) or _FINAL_DRAFT_TAIL.search(first_line))


def extract_display_thinking(text: str, *, streaming: bool = False) -> str:
    """
    Return the user-facing reasoning text for display.

    Strips explicit model meta-scaffolding (headers like ``Thinking Process:``,
    bold/numbered workflow steps like ``1. **Analyze User Input:**``, and
    draft/checklist tails). Plain bulleted or numbered reasoning without
    meta-scaffold markers is preserved.

    When *streaming* is True, returns empty while only scaffold lines exist.
    """
    if not text or not text.strip():
        return ''
    had_meta_header = bool(_THINKING_META_HEADER.search(text.strip()))
    cleaned = _THINKING_META_HEADER.sub('', text.strip()).strip()
    if not cleaned:
        return ''

    lines = cleaned.splitlines()
    has_scaffold = had_meta_header or any(
        _is_scaffold_step_line(line) or _META_TAIL_LINE.match(line.strip())
        for line in lines
    )

    if not has_scaffold:
        return cleaned

    last_scaffold_index = -1
    last_substantive_index = -1
    for index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if _is_scaffold_step_line(stripped):
            last_scaffold_index = index
        elif not _META_TAIL_LINE.match(stripped):
            last_substantive_index = index

    # Keep the trailing prose after the last scaffold marker if present.
    if last_scaffold_index >= 0 and last_substantive_index <= last_scaffold_index:
        return ''

    if last_scaffold_index >= 0:
        paragraphs = [p.strip() for p in re.split(r'\n{2,}', cleaned) if p.strip()]
        last_para_scaffold = -1
        for index, paragraph in enumerate(paragraphs):
            if any(_is_scaffold_step_line(line) for line in paragraph.splitlines()):
                last_para_scaffold = index
        candidates = paragraphs[last_para_scaffold + 1:]
        substantive = [p for p in candidates if not _is_meta_tail_paragraph(p)]
        if substantive:
            result = _strip_scaffold_lines(substantive[-1])
        else:
            # Handle single-paragraph mixed scaffold + conclusion line.
            tail_lines = lines[last_scaffold_index + 1:]
            result = _strip_scaffold_lines('\n'.join(tail_lines))
        if not result:
            return ''
        if streaming and _is_scaffold_paragraph(result):
            return ''
        return result

    # Only meta-tail lines / header existed without scaffold steps.
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', cleaned) if p.strip()]
    substantive = [p for p in paragraphs if not _is_meta_tail_paragraph(p)]
    if not substantive:
        return ''
    if streaming and had_meta_header:
        tail = substantive[-1]
        if any(_STREAMING_STEP_PREFIX.match(line) for line in tail.splitlines()):
            return ''
    result = _strip_scaffold_lines(substantive[-1])
    if not result:
        return ''
    if streaming and _is_scaffold_paragraph(result):
        return ''
    return result
