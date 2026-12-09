import pytest

from rag.chain import RAGChain


class FakeLLM:
    """Fake language model for testing."""

    def __init__(
        self,
        response: str = "RAG combines retrieval and generation.",
    ) -> None:
        self.response = response
        self.system_prompt = ""
        self.user_prompt = ""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return self.response


def test_chain_generates_answer() -> None:
    """Test successful answer generation."""

    llm = FakeLLM()
    chain = RAGChain(llm)

    answer = chain.invoke(
        question="What is RAG?",
        context="RAG combines retrieval and generation.",
    )

    assert answer == "RAG combines retrieval and generation."
    assert llm.system_prompt
    assert "What is RAG?" in llm.user_prompt
    assert "RAG combines retrieval and generation." in llm.user_prompt


def test_chain_strips_response() -> None:
    """Test whitespace removal from the response."""

    chain = RAGChain(FakeLLM("  Answer  "))

    answer = chain.invoke(
        question="What is RAG?",
        context="RAG context.",
    )

    assert answer == "Answer"


def test_empty_question() -> None:
    """Test rejection of an empty question."""

    chain = RAGChain(FakeLLM())

    with pytest.raises(ValueError):
        chain.invoke(
            question="   ",
            context="Some context.",
        )


def test_empty_context() -> None:
    """Test rejection of empty context."""

    chain = RAGChain(FakeLLM())

    with pytest.raises(ValueError):
        chain.invoke(
            question="What is RAG?",
            context="   ",
        )


def test_empty_llm_response() -> None:
    """Test rejection of an empty model response."""

    chain = RAGChain(FakeLLM("   "))

    with pytest.raises(ValueError):
        chain.invoke(
            question="What is RAG?",
            context="Some context.",
        )


def test_invalid_llm_response_type() -> None:
    """Test rejection of a non-string model response."""

    class InvalidLLM:
        def generate(
            self,
            system_prompt: str,
            user_prompt: str,
        ) -> str:
            return None

    chain = RAGChain(InvalidLLM())

    with pytest.raises(TypeError):
        chain.invoke(
            question="What is RAG?",
            context="Some context.",
        )
