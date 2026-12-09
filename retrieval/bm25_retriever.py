"""Retrieve document chunks using BM25 keyword matching."""

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from ingestion.metadata import DocumentChunk


class BM25Retriever:
    """Retrieve document chunks using BM25 keyword matching."""

    def __init__(
        self,
        chunks: list[DocumentChunk] | None = None,
    ) -> None:
        """Initialize the BM25 retriever."""

        self.chunks: list[DocumentChunk] = []
        self.bm25: BM25Okapi | None = None

        if chunks:
            self.index(chunks)

    def clear(self) -> None:
        """Reset the indexed chunks and BM25 index."""
        self.chunks = []
        self.bm25 = None

    def remove_document(self, document_id: str) -> None:
        """Remove all chunks belonging to a single document."""
        if not document_id or not self.chunks:
            return
        remaining = [
            chunk for chunk in self.chunks if chunk.document_id != document_id
        ]
        if not remaining:
            self.clear()
            return
        self.chunks = []
        self.bm25 = None
        self.index(remaining)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Convert text into lowercase word tokens."""

        return re.findall(r"\b\w+\b", text.lower())

    def index(
        self,
        chunks: list[DocumentChunk],
    ) -> None:
        """Add chunks to the existing BM25 index without duplicates."""

        if not chunks:
            raise ValueError("Cannot build BM25 index with empty chunks.")

        combined = {chunk.chunk_id: chunk for chunk in self.chunks}

        for chunk in chunks:
            combined[chunk.chunk_id] = chunk

        updated_chunks = list(combined.values())

        tokenized_corpus = [
            self.tokenize(chunk.text) for chunk in updated_chunks
        ]

        if any(not tokens for tokens in tokenized_corpus):
            raise ValueError("Cannot index chunks containing empty text.")

        self.chunks = updated_chunks
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | Sequence[str] | None = None,
    ) -> list[DocumentChunk]:
        """Retrieve relevant chunks, optionally from one or more documents."""

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.bm25 is None:
            raise ValueError("BM25 index has not been initialized.")

        allowed_ids: set[str] | None = None
        if isinstance(document_id, str):
            allowed_ids = {document_id}
        elif document_id is not None:
            allowed_ids = {str(doc_id) for doc_id in document_id}
            if not allowed_ids:
                return []

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results: list[DocumentChunk] = []

        for index in ranked_indices:
            chunk = self.chunks[index]

            if scores[index] <= 0:
                continue

            if (
                allowed_ids is not None
                and chunk.document_id not in allowed_ids
            ):
                continue

            results.append(chunk)

            if len(results) >= top_k:
                break

        return results
