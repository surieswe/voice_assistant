"""Split documents into retrieval-friendly chunks."""

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from config.settings import settings
from ingestion.metadata import (
    Document,
    DocumentChunk,
)


class DocumentChunker:
    """Split documents into uniquely identified chunks."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = (
            chunk_size if chunk_size is not None else settings.chunk_size
        )

        self.chunk_overlap = (
            chunk_overlap
            if chunk_overlap is not None
            else settings.chunk_overlap
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                " ",
                "",
            ],
        )

    def chunk_document(
        self,
        document: Document,
    ) -> list[DocumentChunk]:
        """Split one page-level document into uniquely identified chunks."""

        texts = self.splitter.split_text(document.text)

        chunks: list[DocumentChunk] = []

        page_number = document.metadata.page_number

        page_identifier = (
            f"page_{page_number}" if page_number is not None else "document"
        )

        for index, text in enumerate(texts):
            metadata = document.metadata.model_dump()

            chunk_id = (
                f"{document.document_id}_{page_identifier}_chunk_{index}"
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    text=text,
                    chunk_index=index,
                    metadata=metadata,
                )
            )

        return chunks

    def chunk_documents(
        self,
        documents: list[Document],
    ) -> list[DocumentChunk]:
        """Split multiple documents."""

        chunks: list[DocumentChunk] = []

        for document in documents:
            chunks.extend(self.chunk_document(document))

        for global_index, chunk in enumerate(chunks):
            chunk.chunk_index = global_index

        return chunks
