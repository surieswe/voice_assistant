"""Orchestrate semantic, keyword, hybrid, and document-level retrieval."""

from ingestion.metadata import DocumentChunk
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import Reranker
from retrieval.retrieval_config import RetrievalConfig
from retrieval.vector_store import VectorStore


class RetrievalPipeline:
    """Orchestrate the complete retrieval pipeline."""

    DOCUMENT_OVERVIEW_PHRASES = (
        "summarize",
        "summarise",
        "summary",
        "executive summary",
        "short summary",
        "brief summary",
        "detailed summary",
        "chapter by chapter",
        "chapter-wise",
        "page by page",
        "page-by-page",
        "simple english",
        "main idea",
        "main ideas",
        "main topic",
        "main topics",
        "main theme",
        "main themes",
        "key idea",
        "key ideas",
        "key concept",
        "key concepts",
        "important concept",
        "important concepts",
        "important point",
        "important points",
        "key point",
        "key points",
        "key takeaway",
        "key takeaways",
        "important takeaway",
        "important takeaways",
        "important numerical",
        "numerical values",
        "key numbers",
        "key figures",
        "overview",
        "give me an overview",
        "high-level",
        "what is this document about",
        "what is the document about",
        "what is this pdf about",
        "what is the pdf about",
        "what is this file about",
        "what is the file about",
        "explain the document",
        "explain this document",
        "explain the pdf",
        "explain this pdf",
        "describe the document",
        "describe this document",
        "document contents",
        "contents of the document",
        "contents of this document",
        "briefly explain",
        "explain briefly",
        "explain the document briefly",
    )

    def __init__(
        self,
        config: RetrievalConfig | None = None,
        vector_store: VectorStore | None = None,
        bm25_retriever: BM25Retriever | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        """Initialize the retrieval pipeline."""

        self.config = config or RetrievalConfig()

        self.vector_store = vector_store or VectorStore()
        self.bm25_retriever = bm25_retriever or BM25Retriever()

        self.reranker = reranker

        if self.config.use_reranker and self.reranker is None:
            self.reranker = Reranker(top_k=self.config.rerank_top_k)

        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_retriever=self.bm25_retriever,
            rrf_k=self.config.rrf_k,
        )

        self.active_document_id: str | None = None
        self.active_document_ids: list[str] | None = None

    @classmethod
    def is_document_overview_query(
        cls,
        query: str,
    ) -> bool:
        """Identify requests requiring document-level retrieval."""

        normalized_query = " ".join(query.lower().split())

        return any(
            phrase in normalized_query
            for phrase in cls.DOCUMENT_OVERVIEW_PHRASES
        )

    def set_active_document(
        self,
        document_id: str | None,
    ) -> None:
        """Restrict retrieval to the selected document."""

        self.active_document_id = document_id
        self.active_document_ids = (
            [document_id] if document_id is not None else None
        )

    def set_active_documents(
        self,
        document_ids: list[str] | None,
    ) -> None:
        """Restrict retrieval to the active in-use document IDs."""
        if document_ids is None:
            self.active_document_id = None
            self.active_document_ids = None
            return
        cleaned = [str(doc_id) for doc_id in document_ids if doc_id]
        self.active_document_ids = cleaned
        self.active_document_id = cleaned[0] if len(cleaned) == 1 else None

    def remove_document(
        self,
        document_id: str,
    ) -> None:
        """Delete a document's vectors and BM25 entries."""
        if not document_id:
            return
        delete_fn = getattr(self.vector_store, "delete_document", None)
        if callable(delete_fn):
            delete_fn(document_id)
        remove_fn = getattr(self.bm25_retriever, "remove_document", None)
        if callable(remove_fn):
            remove_fn(document_id)
        if self.active_document_id == document_id:
            self.active_document_id = None
        if self.active_document_ids is not None:
            self.active_document_ids = [
                doc_id
                for doc_id in self.active_document_ids
                if doc_id != document_id
            ]

    @staticmethod
    def _deduplicate_chunks(
        chunks: list[DocumentChunk],
    ) -> list[DocumentChunk]:
        """Remove duplicate chunks while preserving order."""
        seen_ids: set[str] = set()
        seen_texts: set[str] = set()
        unique: list[DocumentChunk] = []

        for chunk in chunks:
            normalized = " ".join(chunk.text.split())
            if chunk.chunk_id in seen_ids or normalized in seen_texts:
                continue
            seen_ids.add(chunk.chunk_id)
            seen_texts.add(normalized)
            unique.append(chunk)

        return unique

    def get_active_document_chunks(self) -> list[DocumentChunk]:
        """Return all chunks for the active document(s) in reading order."""
        document_ids = getattr(self, "active_document_ids", None)
        if document_ids is not None:
            if not document_ids:
                return []
            target = (
                document_ids[0] if len(document_ids) == 1 else document_ids
            )
            return self.vector_store.get_document_chunks(target)

        document_id = getattr(self, "active_document_id", None)
        if document_id is not None:
            return self.vector_store.get_document_chunks(document_id)

        chunks = getattr(self.bm25_retriever, "chunks", [])
        return sorted(
            chunks,
            key=lambda chunk: (
                int(chunk.metadata.get("page_number") or 0),
                chunk.chunk_index,
            ),
        )

    def clear(self) -> None:
        """Reset the active document, vector store, and BM25 index."""

        self.active_document_id = None
        self.active_document_ids = None
        self.vector_store.clear()
        self.bm25_retriever.clear()

    def index(
        self,
        chunks: list[DocumentChunk],
    ) -> int:
        """Index chunks in semantic and BM25 stores."""

        if not chunks:
            return 0

        stored_count = self.vector_store.add_chunks(chunks)
        self.bm25_retriever.index(chunks)

        return stored_count

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[DocumentChunk]:
        """Retrieve relevant or all document chunks by query intent."""

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        result_limit = top_k if top_k is not None else self.config.rerank_top_k

        if result_limit <= 0:
            raise ValueError("top_k must be greater than zero.")

        document_ids = getattr(self, "active_document_ids", None)
        if document_ids is not None:
            if not document_ids:
                return []
            document_filter: str | list[str] | None = (
                document_ids[0] if len(document_ids) == 1 else document_ids
            )
        else:
            document_filter = getattr(self, "active_document_id", None)

        if document_filter is not None and self.is_document_overview_query(
            query
        ):
            return self.vector_store.get_document_chunks(document_filter)

        bm25_uninitialized = (
            isinstance(self.bm25_retriever, BM25Retriever)
            and self.bm25_retriever.bm25 is None
        )

        if self.config.use_hybrid and not bm25_uninitialized:
            results = self.hybrid_retriever.search(
                query,
                top_k=self.config.hybrid_top_k,
                document_id=document_filter,
            )

        elif self.config.use_semantic:
            try:
                semantic_results = self.vector_store.search(
                    query,
                    limit=self.config.semantic_top_k,
                    document_id=document_filter,
                )
            except TypeError:
                semantic_results = self.vector_store.search(
                    query,
                    limit=self.config.semantic_top_k,
                )

            results = [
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

        elif self.config.use_bm25 and not bm25_uninitialized:
            results = self.bm25_retriever.search(
                query,
                top_k=self.config.bm25_top_k,
                document_id=document_filter,
            )

        elif bm25_uninitialized:
            return []

        else:
            raise ValueError("At least one retrieval method must be enabled.")

        results = self._deduplicate_chunks(results)

        if self.config.use_reranker and self.reranker is not None:
            results = self.reranker.rerank(
                query,
                results,
                top_k=result_limit,
            )

        return results[:result_limit]
