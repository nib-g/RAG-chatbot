# chunking.py
"""Fixed-size character chunking with overlap."""


def chunk_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split text into consecutive character chunks that overlap.

    Each chunk has at most ``max_chars`` characters and starts
    ``max_chars - overlap`` characters after the previous one. The last chunk
    ends at the end of the text and may be shorter.

    Args:
        text: Text to split.
        max_chars: Maximum chunk length in characters; must be an int > 0
            (``bool`` is rejected).
        overlap: Number of characters shared by consecutive chunks; must be an
            int with ``0 <= overlap < max_chars`` (``bool`` is rejected).

    Returns:
        list[str]: The chunks in order; empty for an empty string.

    Raises:
        TypeError: If ``text`` is not a string.
        ValueError: If ``max_chars`` or ``overlap`` is invalid.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be an integer greater than 0")
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise ValueError("overlap must be an integer")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    chunks = []
    step = max_chars - overlap
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])

        if end == len(text):
            break

        start += step

    return chunks


    # raise NotImplementedError