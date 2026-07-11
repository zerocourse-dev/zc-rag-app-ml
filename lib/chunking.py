# Chunking — Splitting Documents for Retrieval
#
# Before you can embed and retrieve, you have to break a document into
# pieces small enough to embed meaningfully but large enough to carry
# context. This module implements word-based sliding windows with overlap.
#
# The overlap matters: a fact that straddles a chunk boundary would be
# lost if chunks did not share words with their neighbours.

from __future__ import annotations


def chunk_document(text, size, overlap):
    """Split text into overlapping word windows.

    Splits on whitespace into words, then emits windows of `size` words
    each, advancing by `size - overlap` words per step. Windows stop once
    one reaches the end of the text (no tiny trailing chunk), and every
    word of the original text appears in at least one chunk.

    @param text: str — the document to split
    @param size: int — number of words per chunk (must be > 0)
    @param overlap: int — words shared between consecutive chunks
        (must be >= 0 and < size)
    @return: list[str] — the chunks, each a space-joined run of words

    Examples:
        >>> chunk_document("a b c d e", size=2, overlap=1)
        ['a b', 'b c', 'c d', 'd e']
        >>> chunk_document("a b c d", size=2, overlap=0)
        ['a b', 'c d']
        >>> chunk_document("", size=3, overlap=1)
        []

    Validate the arguments (raise ValueError on size <= 0 or overlap out
    of range), then walk the word list with the computed step.
    """
    raise NotImplementedError("Implement chunk_document")
