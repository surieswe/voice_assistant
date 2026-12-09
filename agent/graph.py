"""LangGraph workflow for the agentic RAG assistant."""

from functools import partial

from langgraph.graph import END, START, StateGraph

from agent.nodes.answer_generation import (
    answer_generation_node,
    attach_verified_citations,
)
from agent.nodes.answer_quality_check import answer_quality_check_node
from agent.nodes.build_context import BuildContextNode
from agent.nodes.hallucination_check import hallucination_check_node
from agent.nodes.query_analysis import query_analysis_node
from agent.nodes.query_rewriting import query_rewriting_node
from agent.nodes.relevance_grading import (
    RelevanceGrader,
    relevance_grading_node,
)
from agent.nodes.retrieve import RetrieveNode
from agent.state import AgentState
from llm.ollama_client import OllamaClient
from rag.answer_generator import AnswerGenerator
from rag.citation_parser import CitationParser
from rag.context_builder import ContextBuilder
from rag.summarizer import DocumentSummarizer
from retrieval.retrieval_pipeline import RetrievalPipeline


def build_agent_graph(
    retrieval_pipeline: RetrievalPipeline,
    answer_generator: AnswerGenerator,
    llm: OllamaClient,
    citation_parser: CitationParser | None = None,
    context_builder: ContextBuilder | None = None,
    top_k: int | None = None,
    max_retrieval_attempts: int = 3,
):
    """Build and compile the agentic RAG workflow."""

    if max_retrieval_attempts < 1:
        raise ValueError("max_retrieval_attempts must be at least 1.")

    citation_parser = citation_parser or CitationParser()
    context_builder = context_builder or ContextBuilder()

    retrieve_node = RetrieveNode(
        retrieval_pipeline=retrieval_pipeline,
        top_k=top_k,
    )

    build_context_node = BuildContextNode(context_builder)
    summarizer = DocumentSummarizer(llm=llm)

    def summarize_document_node(state: AgentState) -> AgentState:
        """Run hierarchical full-document summarization on retrieved chunks."""
        question = state.get("question", "").strip()
        chunks = state.get("retrieved_chunks", [])
        try:
            summary = summarizer.summarize(question, chunks)
        except Exception as exc:
            return {
                **state,
                "error": f"Answer generation failed: {exc}",
            }

        final_answer, citations = attach_verified_citations(summary, chunks)
        return {
            **state,
            "answer": final_answer,
            "citations": citations,
            "error": None,
        }

    relevance_grader = None

    if retrieval_pipeline.reranker is not None:
        relevance_grader = RelevanceGrader(
            reranker=retrieval_pipeline.reranker,
            minimum_score=-2.0,
        )

    def route_after_query_analysis(state: AgentState) -> str:
        if state.get("error"):
            return "stop"

        return "retrieve"

    def route_after_retrieval(state: AgentState) -> str:
        """Skip similarity grading for document overview requests."""

        if state.get("error"):
            return "stop"

        question = state.get("question", "")

        has_active_docs = (
            retrieval_pipeline.active_document_id is not None
            or bool(getattr(retrieval_pipeline, "active_document_ids", None))
        )
        is_overview_request = (
            has_active_docs
            and retrieval_pipeline.is_document_overview_query(question)
        )

        if is_overview_request and state.get("retrieved_chunks"):
            return "summarize_document"

        return "relevance_grading"

    def route_after_relevance(state: AgentState) -> str:
        if state.get("error"):
            return "stop"

        if state.get("needs_retrieval", False):
            if state.get("retrieval_attempts", 0) < max_retrieval_attempts:
                return "rewrite"

            return "stop"

        return "build_context"

    def route_after_answer_generation(state: AgentState) -> str:
        error = state.get("error") or ""
        if error.startswith("Answer generation failed:"):
            return "stop"
        return "continue"

    def route_after_validation(state: AgentState) -> str:
        if state.get("error"):
            if state.get("retrieval_attempts", 0) < max_retrieval_attempts:
                return "rewrite"

            return "stop"

        return "continue"

    def route_after_rewriting(state: AgentState) -> str:
        if state.get("error"):
            return "stop"

        return "retrieve"

    def mark_failure(state: AgentState) -> AgentState:
        """Return a user-friendly answer when the workflow fails."""

        error = state.get("error")

        if error == "Question cannot be empty." or (
            isinstance(error, str)
            and error.startswith("Answer generation failed:")
        ):
            return state

        return {
            **state,
            "answer": (
                "I couldn't find this information in the uploaded document."
            ),
            "citations": [],
            "error": error
            or (
                "Maximum retrieval attempts reached without "
                "producing a validated answer."
            ),
        }

    workflow = StateGraph(AgentState)

    workflow.add_node("query_analysis", query_analysis_node)
    workflow.add_node("retrieve", retrieve_node)

    workflow.add_node(
        "relevance_grading",
        partial(
            relevance_grading_node,
            grader=relevance_grader,
        ),
    )

    workflow.add_node(
        "query_rewriting",
        partial(
            query_rewriting_node,
            llm=llm,
        ),
    )

    workflow.add_node(
        "build_context",
        build_context_node,
    )

    workflow.add_node(
        "summarize_document",
        summarize_document_node,
    )

    workflow.add_node(
        "answer_generation",
        partial(
            answer_generation_node,
            answer_generator=answer_generator,
        ),
    )

    workflow.add_node(
        "hallucination_check",
        partial(
            hallucination_check_node,
            citation_parser=citation_parser,
        ),
    )

    workflow.add_node(
        "answer_quality_check",
        answer_quality_check_node,
    )

    workflow.add_node(
        "mark_failure",
        mark_failure,
    )

    workflow.add_edge(START, "query_analysis")

    workflow.add_conditional_edges(
        "query_analysis",
        route_after_query_analysis,
        {
            "retrieve": "retrieve",
            "stop": "mark_failure",
        },
    )

    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "summarize_document": "summarize_document",
            "build_context": "build_context",
            "relevance_grading": "relevance_grading",
            "stop": "mark_failure",
        },
    )

    workflow.add_conditional_edges(
        "relevance_grading",
        route_after_relevance,
        {
            "build_context": "build_context",
            "rewrite": "query_rewriting",
            "stop": "mark_failure",
        },
    )

    workflow.add_conditional_edges(
        "query_rewriting",
        route_after_rewriting,
        {
            "retrieve": "retrieve",
            "stop": END,
        },
    )

    workflow.add_edge("build_context", "answer_generation")
    workflow.add_conditional_edges(
        "summarize_document",
        route_after_answer_generation,
        {
            "continue": "hallucination_check",
            "stop": "mark_failure",
        },
    )
    workflow.add_conditional_edges(
        "answer_generation",
        route_after_answer_generation,
        {
            "continue": "hallucination_check",
            "stop": "mark_failure",
        },
    )

    workflow.add_conditional_edges(
        "hallucination_check",
        route_after_validation,
        {
            "continue": "answer_quality_check",
            "rewrite": "query_rewriting",
            "stop": "mark_failure",
        },
    )

    workflow.add_conditional_edges(
        "answer_quality_check",
        route_after_validation,
        {
            "continue": END,
            "rewrite": "query_rewriting",
            "stop": "mark_failure",
        },
    )

    workflow.add_edge("mark_failure", END)

    return workflow.compile()
