"""Extract and validate citations from generated answers."""

import re
from dataclasses import dataclass


@dataclass
class Citation:
    """Represent a source citation."""

    source: str
    page: int | None = None


class CitationParser:
    """Parse citations from generated answers."""

    CITATION_PATTERN = re.compile(
        r"\[source:\s*(?P<source>[^,\]\n]+)"
        r"(?:,\s*page:\s*(?P<page>\d+))?\s*\]",
        re.IGNORECASE,
    )

    @classmethod
    def parse(cls, answer: str) -> list[Citation]:
        """Extract citations from an answer."""

        if not answer.strip():
            return []

        citations = []

        for match in cls.CITATION_PATTERN.finditer(answer):
            source = match.group("source").strip()
            page_value = match.group("page")

            if not source:
                continue

            citations.append(
                Citation(
                    source=source,
                    page=int(page_value) if page_value else None,
                )
            )

        return citations

    @classmethod
    def validate(
        cls,
        citations: list[Citation],
        available_sources: list[str],
    ) -> list[Citation]:
        """Keep citations that refer to available sources."""

        normalized_sources = {
            source.strip().casefold()
            for source in available_sources
            if source.strip()
        }

        return [
            citation
            for citation in citations
            if citation.source.strip().casefold() in normalized_sources
        ]
