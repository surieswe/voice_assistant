from pydantic import BaseModel, Field

from config.settings import settings


class RetrievalConfig(BaseModel):
    """Configuration for the retrieval pipeline."""

    semantic_top_k: int = Field(
        default=settings.top_k_semantic,
        gt=0,
    )

    bm25_top_k: int = Field(
        default=settings.top_k_bm25,
        gt=0,
    )

    hybrid_top_k: int = Field(
        default=settings.top_k_hybrid,
        gt=0,
    )

    rerank_top_k: int = Field(
        default=settings.top_k_rerank,
        gt=0,
    )

    use_semantic: bool = True
    use_bm25: bool = True
    use_hybrid: bool = True
    use_reranker: bool = True

    rrf_k: int = Field(default=60, gt=0)
