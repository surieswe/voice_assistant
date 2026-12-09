"""Build citation-ready context from retrieved document chunks."""

from ingestion.metadata import DocumentChunk


class ContextBuilder:
    """Format retrieved chunks into LLM-ready context."""

    def __init__(
        self,
        max_context_chars: int = 12000,
    ) -> None:
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be greater than zero.")

        self.max_context_chars = max_context_chars

    @staticmethod
    def format_chunk(
        chunk: DocumentChunk,
        index: int,
    ) -> str:
        """Format one chunk with its source metadata."""

        file_name = chunk.metadata.get(
            "file_name",
            "Unknown source",
        )
        page_number = chunk.metadata.get("page_number")

        source = f"[{index}] Source: {file_name}"

        if page_number is not None:
            source += f", Page: {page_number}"

        return f"{source}\nContent:\n{chunk.text.strip()}"

    def build_context(
        self,
        chunks: list[DocumentChunk],
    ) -> str:
        """Build context from retrieved chunks."""

        if not chunks:
            return ""

        formatted_chunks: list[str] = []
        current_length = 0

        for index, chunk in enumerate(chunks, start=1):
            if not chunk.text.strip():
                continue

            formatted = self.format_chunk(
                chunk,
                index,
            )

            separator_length = 2 if formatted_chunks else 0
            required_length = (
                current_length + separator_length + len(formatted)
            )

            if required_length > self.max_context_chars:
                remaining = (
                    self.max_context_chars - current_length - separator_length
                )

                if remaining > 0:
                    formatted_chunks.append(formatted[:remaining])

                break

            formatted_chunks.append(formatted)
            current_length = required_length

        return "\n\n".join(formatted_chunks)
