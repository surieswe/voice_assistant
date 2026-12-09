"""Combine semantic and BM25 retrieval using reciprocal rank fusion."""

from collections import defaultdict
from collections.abc import Sequence

from ingestion.metadata import DocumentChunk
from retrieval.bm25_retriever import BM25Retriever
from retrieval.vector_store import VectorStore


class HybridRetriever:
    """Combine semantic and BM25 retrieval using RRF."""

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        bm25_retriever: BM25Retriever | None = None,
        rrf_k: int = 60,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        self.vector_store = vector_store or VectorStore()
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def reciprocal_rank_fusion(
        self,
        ranked_lists: list[list[DocumentChunk]],
    ) -> list[DocumentChunk]:
        """Combine ranked lists using reciprocal rank fusion."""

        scores: dict[str, float] = defaultdict(float)
        chunks_by_id: dict[str, DocumentChunk] = {}

        for ranked_list in ranked_lists:
            for rank, chunk in enumerate(ranked_list, start=1):
                scores[chunk.chunk_id] += 1.0 / (self.rrf_k + rank)
                chunks_by_id[chunk.chunk_id] = chunk

        ranked_ids = sorted(
            scores,
            key=lambda chunk_id: scores[chunk_id],
            reverse=True,
        )

        return [chunks_by_id[chunk_id] for chunk_id in ranked_ids]

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | Sequence[str] | None = None,
    ) -> list[DocumentChunk]:
        """Perform semantic and keyword retrieval."""

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.bm25_retriever is None:
            raise ValueError("BM25 retriever is not initialized.")

        if document_id is None:
            semantic_results = self.vector_store.search(
                query,
                limit=top_k,
            )
            keyword_results = self.bm25_retriever.search(
                query,
                top_k=top_k,
            )
        else:
            try:
                semantic_results = self.vector_store.search(
                    query,
                    limit=top_k,
                    document_id=document_id,
                )
            except TypeError:
                semantic_results = self.vector_store.search(
                    query,
                    limit=top_k,
                )

            try:
                keyword_results = self.bm25_retriever.search(
                    query,
                    top_k=top_k,
                    document_id=document_id,
                )
            except TypeError:
                keyword_results = self.bm25_retriever.search(
                    query,
                    top_k=top_k,
                )

        semantic_chunks = [
            DocumentChunk(
                chunk_id=point.payload["chunk_id"],
                document_id=point.payload["document_id"],
                text=point.payload["text"],
                chunk_index=point.payload["chunk_index"],
                metadata={
                    key: value
                    for key, value in point.payload.items()
                    if key
                    not in {
                        "chunk_id",
                        "document_id",
                        "text",
                        "chunk_index",
                    }
                },
            )
            for point in semantic_results
            if point.payload is not None
        ]

        combined_results = self.reciprocal_rank_fusion(
            [semantic_chunks, keyword_results]
        )

        return combined_results[:top_k]
