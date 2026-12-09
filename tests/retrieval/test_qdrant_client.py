from qdrant_client import QdrantClient as QdrantSDKClient

from retrieval.qdrant_client import QdrantClient


def test_qdrant_collection_creation() -> None:
    """Test Qdrant collection creation."""

    sdk_client = QdrantSDKClient(location=":memory:")

    client = QdrantClient(client=sdk_client)

    assert not client.collection_exists("test_collection")

    client.create_collection(
        vector_size=384,
        collection_name="test_collection",
    )

    assert client.collection_exists("test_collection")

    collection = client.get_collection("test_collection")

    assert collection.config.params.vectors.size == 384
