"""Answer generation node for the agentic RAG workflow."""

from agent.state import AgentState
from ingestion.metadata import DocumentChunk
from rag.answer_generator import AnswerGenerator
from rag.citation_parser import Citation, CitationParser


def attach_verified_citations(
    answer: str,
    chunks: list[DocumentChunk],
) -> tuple[str, list[Citation]]:
    """Strip unverified citation tags and append verified chunk citations."""
    clean_answer = CitationParser.CITATION_PATTERN.sub(
        "",
        answer,
    ).strip()

    source_pages: list[tuple[str, int | None]] = []
    seen: set[tuple[str, int | None]] = set()

    for chunk in chunks:
        metadata = chunk.metadata
        file_name = metadata.get("file_name")
        page_number = metadata.get("page_number")

        if not file_name:
            continue

        citation_key = (
            str(file_name),
            int(page_number) if page_number is not None else None,
        )
        if citation_key in seen:
            continue

        seen.add(citation_key)
        source_pages.append(citation_key)

    if not source_pages:
        return clean_answer, []

    citation_text = [
        f"[source: {file_name}, page: {page_number}]"
        if page_number is not None
        else f"[source: {file_name}]"
        for file_name, page_number in source_pages
    ]

    full_answer = f"{clean_answer}\n\n" + "\n".join(citation_text)
    return full_answer, CitationParser.parse(full_answer)


def _format_question_with_history(
    question: str,
    chat_history: list[dict[str, str]],
) -> str:
    """Include recent conversation turns for follow-up understanding."""
    recent = [
        turn
        for turn in chat_history[-4:]
        if turn.get("role") in {"user", "assistant"} and turn.get("content")
    ]
    if not recent:
        return question

    history_lines = [
        f"{turn['role'].capitalize()}: {turn['content'][:400]}"
        for turn in recent
    ]
    return (
        "Recent conversation:\n"
        + "\n".join(history_lines)
        + f"\n\nCurrent question: {question}"
    )


def answer_generation_node(
    state: AgentState,
    answer_generator: AnswerGenerator,
) -> AgentState:
    """Generate an answer and attach verified source citations."""

    question = state.get("question", "").strip()
    context = state.get("context", "").strip()
    chat_history = state.get("chat_history") or []

    if not question:
        return {
            **state,
            "error": "Question cannot be empty.",
        }

    if not context:
        return {
            **state,
            "error": "Context cannot be empty.",
        }

    prompt_question = _format_question_with_history(question, chat_history)

    try:
        generated = answer_generator.generate(
            question=prompt_question,
            context=context,
        )
    except Exception as exc:
        return {
            **state,
            "error": f"Answer generation failed: {exc}",
        }

    answer = generated.answer.strip()

    if not answer:
        return {
            **state,
            "error": "Generated answer is empty.",
        }

    relevant_chunks = state.get("retrieved_chunks", [])
    final_answer, citations = attach_verified_citations(
        answer,
        relevant_chunks,
    )

    return {
        **state,
        "answer": final_answer,
        "citations": citations,
        "error": None,
    }
