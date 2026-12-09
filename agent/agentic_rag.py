"""Public interface for the agentic RAG assistant."""

from agent.graph import build_agent_graph
from agent.state import AgentState
from llm.ollama_client import OllamaClient
from rag.answer_generator import AnswerGenerator
from rag.citation_parser import CitationParser
from rag.context_builder import ContextBuilder
from retrieval.retrieval_pipeline import RetrievalPipeline


class AgenticRAG:
    """Orchestrate the complete agentic RAG workflow."""

    NO_ANSWER_MESSAGE = (
        "I couldn't find this information in the uploaded document."
    )

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        answer_generator: AnswerGenerator,
        llm: OllamaClient,
        citation_parser: CitationParser | None = None,
        context_builder: ContextBuilder | None = None,
        top_k: int | None = None,
        max_retrieval_attempts: int = 3,
    ) -> None:
        """Initialize the agentic RAG assistant."""

        self.graph = build_agent_graph(
            retrieval_pipeline=retrieval_pipeline,
            answer_generator=answer_generator,
            llm=llm,
            citation_parser=citation_parser,
            context_builder=context_builder,
            top_k=top_k,
            max_retrieval_attempts=max_retrieval_attempts,
        )

    def invoke(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
    ) -> AgentState:
        """Execute the agent workflow for a user question."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        result = self.graph.invoke(
            {
                "question": question.strip(),
                "chat_history": chat_history or [],
                "retrieval_attempts": 0,
                "retrieved_chunks": [],
                "context": "",
                "answer": "",
                "citations": [],
                "needs_retrieval": True,
                "error": None,
            }
        )

        # Retrieval can legitimately finish without finding
        # supporting information. Convert that internal workflow
        # state into a safe user-facing answer.
        error = result.get("error")
        if (
            error
            and not (
                isinstance(error, str)
                and error.startswith("Answer generation failed:")
            )
            and not result.get("answer", "").strip()
        ):
            result["answer"] = self.NO_ANSWER_MESSAGE
            result["error"] = None
        elif result.get("answer") == self.NO_ANSWER_MESSAGE:
            result["error"] = None

        return result

    def query(self, question: str) -> AgentState:
        """Query the agentic RAG assistant."""

        return self.invoke(question)
