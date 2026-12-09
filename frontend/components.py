"""Reusable presentation helpers for NLP Lens."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st


def safe_text(
    value: Any,
    fallback: str = "—",
) -> str:
    """Convert an arbitrary value to safe display text."""

    if value is None:
        return html.escape(fallback)

    return html.escape(str(value))


def citation_value(
    citation: Any,
    key: str,
    default: Any = None,
) -> Any:
    """Read a citation field from a dictionary or object."""

    if isinstance(citation, dict):
        return citation.get(
            key,
            default,
        )

    return getattr(
        citation,
        key,
        default,
    )


def _clean_source_name(
    source: Any,
) -> str:
    """Remove internal UUID prefixes from document names."""

    text = str(
        source or "Uploaded document"
    )

    if "_" not in text:
        return text

    prefix, remainder = text.split(
        "_",
        maxsplit=1,
    )

    if (
        len(prefix.replace("-", "")) == 32
        and remainder
    ):
        return remainder

    return text


def _citation_details(
    citation: Any,
) -> tuple[str, str]:
    """Extract source name and metadata."""

    source = _clean_source_name(
        citation_value(
            citation,
            "source",
        )
        or citation_value(
            citation,
            "source_name",
        )
        or citation_value(
            citation,
            "filename",
        )
        or citation_value(
            citation,
            "document_name",
        )
        or "Uploaded document"
    )

    page = citation_value(
        citation,
        "page",
    )

    chunk = citation_value(
        citation,
        "chunk_id",
    )

    details: list[str] = []

    if page is not None:
        details.append(
            f"Page {page}"
        )

    if chunk:
        details.append(
            f"Chunk {chunk}"
        )

    return (
        source,
        " · ".join(details),
    )


def _citation_preview(
    citation: Any,
) -> str:
    """Extract the best available text preview from a citation."""

    preview_keys = (
        "text",
        "content",
        "page_content",
        "snippet",
        "passage",
        "chunk_text",
        "context",
    )

    for key in preview_keys:
        value = citation_value(
            citation,
            key,
        )

        if (
            isinstance(value, str)
            and value.strip()
        ):
            return value.strip()

    return ""


def render_citations(
    citations: list[Any] | None,
) -> None:
    """
    Render citations below an assistant response.

    This remains available because the voice interface also
    imports and uses this function.
    """

    if not citations:
        return

    with st.expander(
        f"Sources · {len(citations)}",
        expanded=False,
    ):
        for index, citation in enumerate(
            citations,
            start=1,
        ):
            source, metadata = _citation_details(
                citation
            )

            metadata_html = ""

            if metadata:
                metadata_html = (
                    '<div class="vm-citation-meta">'
                    f"{safe_text(metadata, '')}"
                    "</div>"
                )

            st.markdown(
                f"""
                <div class="vm-citation">
                    <div class="vm-citation-row">
                        <span class="vm-citation-number">
                            {index}
                        </span>

                        <div class="vm-citation-content">
                            <div class="vm-citation-source">
                                {safe_text(source)}
                            </div>

                            {metadata_html}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _build_source_item(
    citation: Any,
    index: int,
    contexts: list[str],
) -> dict[str, Any]:
    """Build a display-ready source item."""

    source, metadata = _citation_details(
        citation
    )

    page = citation_value(
        citation,
        "page",
    )

    preview = _citation_preview(
        citation
    )

    if (
        not preview
        and 0 <= index < len(contexts)
    ):
        preview = contexts[index]

    return {
        "source": source,
        "metadata": metadata,
        "page": page,
        "preview": preview,
        "index": index + 1,
    }


def render_source_panel(
    citations: list[Any] | None,
    contexts: list[str] | None = None,
) -> None:
    """Render the fixed right-side source preview panel."""

    citations = citations or []
    contexts = contexts or []

    st.markdown(
        """
        <div class="nlp-source-panel">
            <div class="nlp-source-panel-title">
                Sources
            </div>

            <div class="nlp-source-panel-subtitle">
                References used for this answer
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not citations:
        st.markdown(
            """
            <div class="nlp-source-empty">
                <div class="nlp-source-empty-icon">
                    ◇
                </div>

                <div class="nlp-source-empty-title">
                    No sources yet
                </div>

                <div class="nlp-source-empty-text">
                    Sources used by the assistant
                    will appear here.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return

    source_items = [
        _build_source_item(
            citation,
            index,
            contexts,
        )
        for index, citation in enumerate(
            citations
        )
    ]

    for item in source_items:
        source = item["source"]
        metadata = item["metadata"]
        page = item["page"]
        preview = item["preview"]
        index = item["index"]

        page_label = (
            f"p. {page}"
            if page is not None
            else ""
        )

        metadata_html = ""

        if metadata:
            metadata_html = (
                '<div class="nlp-source-meta">'
                f"{safe_text(metadata, '')}"
                "</div>"
            )

        if preview:
            preview_text = preview.strip()

            if len(preview_text) > 220:
                preview_text = (
                    preview_text[:220].rstrip()
                    + "..."
                )

            preview_html = (
                '<div class="nlp-source-highlight">'
                f"{safe_text(preview_text)}"
                "</div>"
            )

        else:
            preview_html = (
                '<div class="nlp-source-placeholder">'
                "Highlighted passage from your "
                "document that supports the answer."
                "</div>"
            )

        st.markdown(
            f"""
            <div class="nlp-source-card">

                <div class="nlp-source-card-top">
                    <div class="nlp-source-name">
                        {safe_text(source)}
                    </div>

                    <div class="nlp-source-page">
                        {safe_text(page_label, "")}
                    </div>
                </div>

                {preview_html}

                {metadata_html}

                <div class="nlp-source-number">
                    Source {index}
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

        st.button(
            "Open full page",
            key=f"nlp_source_open_{index}",
            use_container_width=True,
        )