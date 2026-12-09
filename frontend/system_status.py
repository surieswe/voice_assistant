
"""NLP Lens application and local-service status panel."""

import streamlit as st

from config.settings import settings
from frontend.components import safe_text


def render_system_status() -> None:
    """Show configured local model and vector database endpoints."""

    with st.sidebar:
        with st.expander(
            "System configuration",
            expanded=False,
        ):
            st.markdown(
                """
                <div style="
                    display:flex;
                    align-items:center;
                    gap:9px;
                    margin:4px 0 13px;
                ">
                    <span class="vm-status-dot"></span>
                    <span style="
                        color:#26734f;
                        font-size:12px;
                        font-weight:700;
                    ">
                        Workspace active
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div style="
                    background:#fff7f9;
                    border:1px solid #f0dce3;
                    border-radius:12px;
                    padding:11px 12px;
                    margin-bottom:8px;
                ">
                    <div style="
                        color:#9b8790;
                        font-size:10px;
                        font-weight:700;
                        letter-spacing:.5px;
                        margin-bottom:5px;
                    ">LANGUAGE MODEL</div>
                    <div style="
                        color:#5b1831;
                        font-size:12px;
                        font-weight:650;
                        overflow-wrap:anywhere;
                    ">{safe_text(settings.ollama_model)}</div>
                </div>

                <div style="
                    background:#fff7f9;
                    border:1px solid #f0dce3;
                    border-radius:12px;
                    padding:11px 12px;
                    margin-bottom:8px;
                ">
                    <div style="
                        color:#9b8790;
                        font-size:10px;
                        font-weight:700;
                        letter-spacing:.5px;
                        margin-bottom:5px;
                    ">OLLAMA ENDPOINT</div>
                    <div style="
                        color:#5b1831;
                        font-size:11px;
                        overflow-wrap:anywhere;
                    ">{safe_text(settings.ollama_base_url)}</div>
                </div>

                <div style="
                    background:#fff7f9;
                    border:1px solid #f0dce3;
                    border-radius:12px;
                    padding:11px 12px;
                ">
                    <div style="
                        color:#9b8790;
                        font-size:10px;
                        font-weight:700;
                        letter-spacing:.5px;
                        margin-bottom:5px;
                    ">VECTOR DATABASE</div>
                    <div style="
                        color:#5b1831;
                        font-size:11px;
                        overflow-wrap:anywhere;
                    ">{safe_text(settings.qdrant_url)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
