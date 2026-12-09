from dataclasses import dataclass


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for an LLM."""

    provider: str
    model_name: str
    temperature: float = 0.0
    max_tokens: int = 1024


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for an embedding model."""

    model_name: str
    device: str = "cpu"


@dataclass(frozen=True)
class RerankerConfig:
    """Configuration for a cross-encoder reranker."""

    model_name: str
    top_k: int = 5


DEFAULT_LLM_CONFIG = LLMConfig(
    provider="ollama",
    model_name="qwen2.5:7b",
    temperature=0.0,
    max_tokens=1024,
)

DEFAULT_EMBEDDING_CONFIG = EmbeddingConfig(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    device="cpu",
)

DEFAULT_RERANKER_CONFIG = RerankerConfig(
    model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
    top_k=5,
)
