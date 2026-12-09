from ingestion.metadata import Document


class DocumentDeduplicator:
    """Remove duplicate documents."""

    def deduplicate(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """Remove documents with duplicate hashes."""

        seen_hashes: set[str] = set()

        unique_documents: list[Document] = []

        for document in documents:
            content_hash = document.metadata.content_hash

            if content_hash in seen_hashes:
                continue

            seen_hashes.add(content_hash)
            unique_documents.append(document)

        return unique_documents
