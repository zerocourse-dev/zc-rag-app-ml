"""Tests for chunking. Students: DO NOT modify this file."""

import pytest

from lib.chunking import chunk_document


class TestChunkDocument:
    def test_no_overlap_even_split(self):
        assert chunk_document("a b c d", size=2, overlap=0) == ["a b", "c d"]

    def test_overlap_shares_words(self):
        # step = size - overlap = 1; windows advance one word at a time
        # and stop once a window reaches the end (no tiny trailing tail).
        assert chunk_document("a b c d e", size=2, overlap=1) == [
            "a b", "b c", "c d", "d e",
        ]

    def test_empty_text_returns_empty_list(self):
        assert chunk_document("", size=3, overlap=1) == []

    def test_whitespace_only_returns_empty_list(self):
        assert chunk_document("   \n\t ", size=3, overlap=1) == []

    def test_text_shorter_than_size_is_one_chunk(self):
        assert chunk_document("a b", size=5, overlap=2) == ["a b"]

    def test_no_word_is_lost(self):
        text = " ".join(str(i) for i in range(23))
        chunks = chunk_document(text, size=5, overlap=2)
        seen = set()
        for c in chunks:
            seen.update(c.split())
        assert seen == {str(i) for i in range(23)}

    def test_last_chunk_reaches_the_end(self):
        chunks = chunk_document("a b c d e f g", size=3, overlap=1)
        # step = 2: [a b c], [c d e], [e f g] — the last window ends on 'g'
        assert chunks[0] == "a b c"
        assert chunks[-1] == "e f g"
        assert "g" in chunks[-1].split()

    def test_normalizes_internal_whitespace(self):
        assert chunk_document("a    b\tc", size=3, overlap=0) == ["a b c"]

    def test_size_must_be_positive(self):
        with pytest.raises(ValueError):
            chunk_document("a b c", size=0, overlap=0)

    def test_overlap_must_be_less_than_size(self):
        with pytest.raises(ValueError):
            chunk_document("a b c", size=2, overlap=2)

    def test_negative_overlap_rejected(self):
        with pytest.raises(ValueError):
            chunk_document("a b c", size=2, overlap=-1)

    def test_consecutive_chunks_overlap_by_exactly_overlap(self):
        chunks = chunk_document("w1 w2 w3 w4 w5 w6", size=3, overlap=1)
        first = chunks[0].split()
        second = chunks[1].split()
        # last `overlap` words of first == first `overlap` words of second
        assert first[-1:] == second[:1]
