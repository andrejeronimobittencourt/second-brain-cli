"""Helpers for merging streamed LLM content chunks."""


# LLM: Large Language Model — the AI model generating streamed responses.
def merge_stream_content(
    previous: str,
    piece: str,
    *,
    cumulative: bool = False,
) -> str:
    """
    Merge one streamed ``content`` field into running assistant text.

    Standard Ollama streams emit incremental token deltas (``cumulative=False``),
    so *piece* is concatenated directly to avoid dropping repeated tokens such
    as ``"-"``, ``" "``, or ``"I"``. Set ``cumulative=True`` only for providers
    that emit the full accumulated text on each chunk.
    """
    if not piece:
        return previous
    if not previous:
        return piece
    if cumulative:
        if piece.startswith(previous):
            return piece
        if previous.startswith(piece):
            return previous
    return previous + piece
