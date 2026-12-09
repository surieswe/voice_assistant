"""Hierarchical map-reduce document summarization."""

from __future__ import annotations

from typing import Protocol

from ingestion.metadata import DocumentChunk
from rag.context_builder import ContextBuilder


class SummarizerLLM(Protocol):
    """Minimal LLM interface required by DocumentSummarizer."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a response from system and user prompts."""
        ...


SUMMARIZER_SYSTEM_PROMPT = (
    "You are an accurate document summarization assistant. "
    "Use ONLY the provided document excerpts. Preserve key facts, "
    "terminology, numerical values, and page references (e.g. Page 2). "
    "Do not invent information or repeat points unnecessarily."
)


class DocumentSummarizer:
    """Summarize full documents using single-pass or map-reduce."""

    def __init__(
        self,
        llm: SummarizerLLM,
        batch_char_limit: int = 4000,
    ) -> None:
        if batch_char_limit <= 0:
            raise ValueError("batch_char_limit must be greater than zero.")
        self.llm = llm
        self.batch_char_limit = batch_char_limit

    @staticmethod
    def detect_style_instruction(query: str) -> str:
        """Return tailored summarization instructions for the request."""
        lower = query.lower()

        if "page by page" in lower or "page-by-page" in lower:
            return (
                "Provide a clear page-by-page summary. Group key points "
                "under each page number (e.g., Page 1, Page 2)."
            )
        if "chapter by chapter" in lower or "chapter-wise" in lower:
            return (
                "Provide a chapter-by-chapter or section-by-section summary, "
                "preserving headings and page references."
            )
        if any(
            kw in lower
            for kw in ("numerical", "numbers", "figures", "statistics")
        ):
            return (
                "Extract all important numerical values, metrics, dates, "
                "quantities, and percentages from the document, explaining "
                "each value's context and page reference."
            )
        if "simple english" in lower or "simple language" in lower:
            return (
                "Summarize the document in plain, simple English that is "
                "easy to understand, explaining technical terms clearly."
            )
        if "executive summary" in lower:
            return (
                "Write a concise executive summary covering the document's "
                "purpose, core findings, important metrics, and conclusions."
            )
        if "short summary" in lower or "brief" in lower:
            return (
                "Provide a concise short summary in 3 to 5 clear sentences "
                "or bullet points covering the core message."
            )
        if "detailed summary" in lower:
            return (
                "Provide a thorough, well-structured detailed summary "
                "covering all major sections, facts, terminology, numerical "
                "details, and page references."
            )
        if any(
            kw in lower
            for kw in (
                "key point",
                "takeaway",
                "important point",
                "concept",
                "main idea",
                "main topic",
            )
        ):
            return (
                "Present the main ideas, key concepts, and takeaways as "
                "concise, structured bullet points with page references."
            )
        return (
            "Provide a clear, well-structured summary of the entire document, "
            "highlighting the main topic, key points, important facts or "
            "numbers, and page references."
        )

    def _batch_chunks(
        self,
        chunks: list[DocumentChunk],
    ) -> list[str]:
        """Group formatted chunks into bounded character batches."""
        batches: list[str] = []
        current: list[str] = []
        current_len = 0

        for index, chunk in enumerate(chunks, start=1):
            if not chunk.text.strip():
                continue
            formatted = ContextBuilder.format_chunk(chunk, index)
            if len(formatted) > self.batch_char_limit:
                if current:
                    batches.append("\n\n".join(current))
                    current = []
                    current_len = 0
                batches.append(formatted[: self.batch_char_limit])
                continue

            extra = len(formatted) + (2 if current else 0)
            if current and current_len + extra > self.batch_char_limit:
                batches.append("\n\n".join(current))
                current = [formatted]
                current_len = len(formatted)
            else:
                current.append(formatted)
                current_len += extra

        if current:
            batches.append("\n\n".join(current))

        return batches

    def _summarize_batch(
        self,
        batch_text: str,
        batch_index: int,
        total_batches: int,
    ) -> str:
        """Summarize one section batch during the map phase."""
        prompt = (
            f"You are summarizing part {batch_index} of {total_batches} "
            f"of a document.\n\n"
            f"<excerpts>\n{batch_text}\n</excerpts>\n\n"
            "Extract all key facts, concepts, terminology, numerical values, "
            "and page references from these excerpts in concise bullet points."
        )
        return self.llm.generate(
            system_prompt=SUMMARIZER_SYSTEM_PROMPT,
            user_prompt=prompt,
        ).strip()

    def _reduce_summaries(
        self,
        summaries: list[str],
        query: str,
        style_instruction: str,
    ) -> str:
        """Combine intermediate summaries into a coherent final response."""
        combined = "\n\n".join(
            f"Section {idx}:\n{summary}"
            for idx, summary in enumerate(summaries, start=1)
        )

        # Recursively reduce if intermediate summaries are still large.
        if len(combined) > self.batch_char_limit * 2 and len(summaries) > 2:
            mid = len(summaries) // 2
            left = self._reduce_summaries(
                summaries[:mid],
                query,
                "Condense into coherent bullet points preserving all facts, "
                "numbers, and page references.",
            )
            right = self._reduce_summaries(
                summaries[mid:],
                query,
                "Condense into coherent bullet points preserving all facts, "
                "numbers, and page references.",
            )
            combined = f"Part 1:\n{left}\n\nPart 2:\n{right}"

        prompt = (
            f"User request: {query}\n"
            f"Instructions: {style_instruction}\n"
            "Combine the section summaries below into one coherent, "
            "non-repetitive final response grounded strictly in the document."
            f"\n\n<section_summaries>\n{combined}\n</section_summaries>"
        )
        return self.llm.generate(
            system_prompt=SUMMARIZER_SYSTEM_PROMPT,
            user_prompt=prompt,
        ).strip()

    def summarize(
        self,
        query: str,
        chunks: list[DocumentChunk],
    ) -> str:
        """Summarize all supplied chunks using single-pass or map-reduce."""
        if not query.strip():
            raise ValueError("Summary query cannot be empty.")
        if not chunks:
            raise ValueError("Cannot summarize empty chunks.")

        ordered = sorted(
            chunks,
            key=lambda chunk: (
                int(chunk.metadata.get("page_number") or 0),
                chunk.chunk_index,
            ),
        )
        style_instruction = self.detect_style_instruction(query)
        batches = self._batch_chunks(ordered)

        if not batches:
            raise ValueError(
                "Document contains no readable text to summarize."
            )

        if len(batches) == 1:
            prompt = (
                f"User request: {query}\n"
                f"Instructions: {style_instruction}\n\n"
                f"<document>\n{batches[0]}\n</document>"
            )
            return self.llm.generate(
                system_prompt=SUMMARIZER_SYSTEM_PROMPT,
                user_prompt=prompt,
            ).strip()

        intermediate = [
            self._summarize_batch(batch, idx, len(batches))
            for idx, batch in enumerate(batches, start=1)
        ]
        return self._reduce_summaries(intermediate, query, style_instruction)
