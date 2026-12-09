import hashlib
from pathlib import Path


def calculate_file_hash(
    file_path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Calculate SHA-256 hash for a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        while chunk := file.read(chunk_size):
            sha256.update(chunk)

    return sha256.hexdigest()


def calculate_text_hash(text: str) -> str:
    """Calculate SHA-256 hash for text."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
