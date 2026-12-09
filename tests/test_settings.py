from config.settings import settings


def test_settings_load() -> None:
    """Verify application settings load."""

    assert settings.app_name
    assert settings.app_version
    assert settings.ollama_base_url
    assert settings.ollama_model


def test_qdrant_url() -> None:
    """Verify Qdrant URL construction."""

    assert settings.qdrant_url.startswith("http://")

    assert str(settings.qdrant_port) in (settings.qdrant_url)


def test_project_root() -> None:
    """Verify project root exists."""

    assert settings.project_root.exists()


def test_chunk_configuration() -> None:
    """Verify chunk configuration."""

    assert settings.chunk_size > 0

    assert settings.chunk_overlap >= 0

    assert settings.chunk_overlap < settings.chunk_size
