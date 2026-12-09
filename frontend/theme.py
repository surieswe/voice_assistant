"""Apply the NLP Lens frontend theme."""

import streamlit as st

from frontend.styles import load_stylesheet


def apply_theme() -> None:
    """Load and apply the global NLP Lens stylesheet."""
    css = load_stylesheet()

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True,
    )
