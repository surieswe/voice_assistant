from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(
        default="Voice-Enabled Agentic RAG Knowledge Assistant",
        alias="APP_NAME",
    )

    app_version: str = Field(
        default="0.1.0",
        alias="APP_VERSION",
    )

    environment: str = Field(
        default="development",
        alias="ENVIRONMENT",
    )

    debug: bool = Field(
        default=True,
        alias="DEBUG",
    )

    # Ollama
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        alias="OLLAMA_BASE_URL",
    )

    ollama_model: str = Field(
        default="qwen2.5:7b",
        alias="OLLAMA_MODEL",
    )

    # Embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )

    embedding_device: str = Field(
        default="cpu",
        alias="EMBEDDING_DEVICE",
    )

    # Qdrant
    qdrant_host: str = Field(
        default="localhost",
        alias="QDRANT_HOST",
    )

    qdrant_port: int = Field(
        default=6333,
        alias="QDRANT_PORT",
    )

    qdrant_collection: str = Field(
        default="knowledge_base",
        alias="QDRANT_COLLECTION",
    )

    # Retrieval
    top_k_semantic: int = Field(
        default=10,
        alias="TOP_K_SEMANTIC",
    )

    top_k_bm25: int = Field(
        default=10,
        alias="TOP_K_BM25",
    )

    top_k_hybrid: int = Field(
        default=10,
        alias="TOP_K_HYBRID",
    )

    top_k_rerank: int = Field(
        default=5,
        alias="TOP_K_RERANK",
    )

    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RERANKER_MODEL",
    )

    # Chunking
    chunk_size: int = Field(
        default=800,
        alias="CHUNK_SIZE",
    )

    chunk_overlap: int = Field(
        default=120,
        alias="CHUNK_OVERLAP",
    )

    # Agent
    max_agent_retries: int = Field(
        default=2,
        alias="MAX_AGENT_RETRIES",
    )

    relevance_threshold: float = Field(
        default=0.60,
        alias="RELEVANCE_THRESHOLD",
    )

    hallucination_threshold: float = Field(
        default=0.70,
        alias="HALLUCINATION_THRESHOLD",
    )

    answer_quality_threshold: float = Field(
        default=0.70,
        alias="ANSWER_QUALITY_THRESHOLD",
    )

    # Paths
    documents_dir: str = Field(
        default="data/documents",
        alias="DOCUMENTS_DIR",
    )

    processed_dir: str = Field(
        default="data/processed",
        alias="PROCESSED_DIR",
    )

    chunks_dir: str = Field(
        default="data/chunks",
        alias="CHUNKS_DIR",
    )

    evaluation_dir: str = Field(
        default="data/evaluation",
        alias="EVALUATION_DIR",
    )

    datasets_dir: str = Field(
        default="data/datasets",
        alias="DATASETS_DIR",
    )

    models_dir: str = Field(
        default="models",
        alias="MODELS_DIR",
    )

    # Voice
    whisper_model: str = Field(
        default="base",
        alias="WHISPER_MODEL",
    )

    tts_enabled: bool = Field(
        default=True,
        alias="TTS_ENABLED",
    )

    # Logging
    log_level: str = Field(
        default="INFO",
        alias="LOG_LEVEL",
    )

    log_file: str = Field(
        default="logs/app.log",
        alias="LOG_FILE",
    )

    @property
    def qdrant_url(self) -> str:
        """Return the complete Qdrant URL."""
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def project_root(self) -> Path:
        """Return the project root directory."""
        return PROJECT_ROOT

    def get_path(self, relative_path: str) -> Path:
        """Convert a project-relative path into an absolute path."""
        return PROJECT_ROOT / relative_path


settings = Settings()
