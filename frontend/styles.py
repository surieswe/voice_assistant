"""Shared stylesheet helpers."""

from pathlib import Path

STYLESHEET_PATH = Path(__file__).resolve().parent / "styles.css"


def load_stylesheet() -> str:
    """Return the global stylesheet text."""
    if not STYLESHEET_PATH.is_file():
        raise FileNotFoundError(f"Stylesheet not found: {STYLESHEET_PATH}")
    return STYLESHEET_PATH.read_text(encoding="utf-8")
