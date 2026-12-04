# test_chunking.py
# test_chunking.py
import pytest

from chunking import chunk_text


def test_splits_text_with_overlap():
    assert chunk_text("abcdefghij", max_chars=4, overlap=1) == [
        "abcd",
        "defg",
        "ghij",
    ]


def test_empty_text_returns_no_chunks():
    assert chunk_text("", max_chars=4, overlap=1) == []


@pytest.mark.parametrize(
    ("max_chars", "overlap"),
    [(0, 0), (4, -1), (4, 4), (4, 5)],
)
def test_rejects_invalid_sizes(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", max_chars=max_chars, overlap=overlap)

@pytest.mark.parametrize(
    ("text", "max_chars", "overlap"),
    [(123, 4, 1), ("text", True, 1), ("text", 4, "1")],
)
def test_rejects_invalid_types(text, max_chars, overlap):
    with pytest.raises((TypeError, ValueError)):
        chunk_text(text, max_chars=max_chars, overlap=overlap)
