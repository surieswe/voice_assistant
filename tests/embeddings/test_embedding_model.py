from typing import Any

import pytest

from embeddings.embedding_model import EmbeddingModel


class FakeSentenceTransformer:
    """Fake embedding model for unit tests."""

    def get_embedding_dimension(self) -> int:
        """Return a fake embedding dimension."""

        return 4

    def encode(
        self,
        texts: str | list[str],
        **kwargs: Any,
    ) -> Any:
        """Return deterministic fake embeddings."""

        if isinstance(texts, str):
            return [0.1, 0.2, 0.3, 0.4]

        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def test_embedding_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test embedding dimension."""

    monkeypatch.setattr(
        "embeddings.embedding_model.SentenceTransformer",
        lambda *args, **kwargs: FakeSentenceTransformer(),
    )

    model = EmbeddingModel()

    assert model.dimension == 4


def test_embed_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test single-text embedding."""

    monkeypatch.setattr(
        "embeddings.embedding_model.SentenceTransformer",
        lambda *args, **kwargs: FakeSentenceTransformer(),
    )

    model = EmbeddingModel()

    embedding = model.embed_text("Hello world")

    assert len(embedding) == 4
    assert embedding == [
        0.1,
        0.2,
        0.3,
        0.4,
    ]


def test_embed_texts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test batch embeddings."""

    monkeypatch.setattr(
        "embeddings.embedding_model.SentenceTransformer",
        lambda *args, **kwargs: FakeSentenceTransformer(),
    )

    model = EmbeddingModel()

    embeddings = model.embed_texts(
        [
            "First document",
            "Second document",
        ]
    )

    assert len(embeddings) == 2
    assert all(len(embedding) == 4 for embedding in embeddings)


def test_empty_text_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty text is rejected."""

    monkeypatch.setattr(
        "embeddings.embedding_model.SentenceTransformer",
        lambda *args, **kwargs: FakeSentenceTransformer(),
    )

    model = EmbeddingModel()

    with pytest.raises(ValueError, match="empty text"):
        model.embed_text("   ")


def test_empty_texts_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty text in a batch is rejected."""

    monkeypatch.setattr(
        "embeddings.embedding_model.SentenceTransformer",
        lambda *args, **kwargs: FakeSentenceTransformer(),
    )

    model = EmbeddingModel()

    with pytest.raises(ValueError, match="empty text"):
        model.embed_texts(
            [
                "valid text",
                "   ",
            ]
        )
