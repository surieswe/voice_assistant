from rag.citation_parser import (
    Citation,
    CitationParser,
)


def test_parse_citation_with_page() -> None:
    """Test extraction of a citation with a page number."""

    answer = "RAG combines retrieval and generation [source: rag.pdf, page: 3]"

    citations = CitationParser.parse(answer)

    assert len(citations) == 1
    assert citations[0] == Citation(
        source="rag.pdf",
        page=3,
    )


def test_parse_citation_without_page() -> None:
    """Test extraction of a citation without a page number."""

    answer = "Example statement [source: notes.txt]"

    citations = CitationParser.parse(answer)

    assert len(citations) == 1
    assert citations[0].source == "notes.txt"
    assert citations[0].page is None


def test_parse_multiple_citations() -> None:
    """Test extraction of multiple citations."""

    answer = (
        "First statement [source: a.pdf, page: 1]. "
        "Second statement [source: b.txt, page: 4]."
    )

    citations = CitationParser.parse(answer)

    assert len(citations) == 2
    assert citations[0].source == "a.pdf"
    assert citations[1].source == "b.txt"


def test_parse_empty_answer() -> None:
    """Test handling of an empty answer."""

    assert CitationParser.parse("   ") == []


def test_validate_citations() -> None:
    """Test validation against available source filenames."""

    citations = [
        Citation(source="rag.pdf", page=3),
        Citation(source="unknown.pdf", page=5),
    ]

    valid = CitationParser.validate(
        citations,
        ["rag.pdf"],
    )

    assert len(valid) == 1
    assert valid[0].source == "rag.pdf"


def test_validate_is_case_insensitive() -> None:
    """Test case-insensitive source validation."""

    citations = [
        Citation(source="RAG.PDF", page=2),
    ]

    valid = CitationParser.validate(
        citations,
        ["rag.pdf"],
    )

    assert len(valid) == 1


def test_validate_empty_sources() -> None:
    """Test that no citations are valid without sources."""

    citations = [
        Citation(source="rag.pdf", page=1),
    ]

    assert CitationParser.validate(citations, []) == []
