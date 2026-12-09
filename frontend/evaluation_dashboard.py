"""NLP Lens per-chat RAGAS evaluation dashboard."""

from __future__ import annotations

import math
from typing import Any

import streamlit as st

from evaluation.ragas_evaluator import RagasEvaluator
from frontend.db import (
    DEFAULT_DB_PATH,
    get_chat,
    get_chat_evaluation,
    get_messages,
    list_chat_evaluations,
    list_chats,
    save_chat_evaluation,
)

METRIC_LABELS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer relevancy",
    "context_precision": "Context precision",
    "context_recall": "Context recall",
}


def _get_score(
    scores: dict[str, Any],
    metric: str,
) -> float | None:
    """Return a finite numeric score."""
    value = scores.get(metric)
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _score_status(score: float | None) -> tuple[str, str]:
    """Return a readable status label and color for a metric score."""
    if score is None:
        return "Unavailable", "#9b8790"
    if score >= 0.70:
        return "Good", "#26734f"
    if score >= 0.40:
        return "Needs review", "#a66a16"
    return "Low", "#b42336"


def _collect_chat_qa_turns(
    chat_id: str,
    retrieval_pipeline=None,
    db_path=DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Pair user questions with assistant answers and contexts for a chat."""
    messages = get_messages(chat_id, db_path=db_path)
    turns: list[dict[str, Any]] = []
    pending_question: str | None = None

    for msg in messages:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue

        if role == "user":
            pending_question = content
        elif role == "assistant" and pending_question:
            contexts = list(msg.get("contexts") or [])
            source = msg.get("source") or "nlp"
            if (
                source == "pdf"
                and not contexts
                and retrieval_pipeline is not None
            ):
                try:
                    chunks = retrieval_pipeline.retrieve(pending_question)
                    contexts = [
                        c.text for c in chunks[:5] if getattr(c, "text", None)
                    ]
                except Exception:
                    contexts = []

            if source == "pdf" and contexts:
                turns.append(
                    {
                        "question": pending_question,
                        "answer": content,
                        "contexts": contexts,
                        "source": source,
                    }
                )
            pending_question = None

    return turns


def evaluate_chat_by_id(
    chat_id: str,
    retrieval_pipeline=None,
    *,
    evaluator: RagasEvaluator | None = None,
    db_path=DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Run RAGAS evaluation across all PDF-grounded turns in a chat."""
    chat = get_chat(chat_id, db_path=db_path)
    if chat is None:
        raise ValueError("Selected chat does not exist yet.")

    turns = _collect_chat_qa_turns(
        chat_id,
        retrieval_pipeline=retrieval_pipeline,
        db_path=db_path,
    )
    if not turns:
        raise ValueError(
            "This chat has no PDF-grounded Q&A turns with retrieved context "
            "to evaluate yet."
        )

    embedding_model = (
        getattr(
            getattr(retrieval_pipeline, "vector_store", None),
            "embedding_model",
            None,
        )
        if retrieval_pipeline is not None
        else None
    )
    ragas_eval = evaluator or RagasEvaluator(embedding_model=embedding_model)

    evaluated_turns: list[dict[str, Any]] = []
    metric_buckets: dict[str, list[float]] = {
        "faithfulness": [],
        "answer_relevancy": [],
        "context_precision": [],
        "context_recall": [],
    }

    for turn in turns:
        scores = ragas_eval.evaluate_live(
            question=turn["question"],
            answer=turn["answer"],
            contexts=turn["contexts"],
        )
        turn_record: dict[str, Any] = {
            "question": turn["question"],
            "answer": turn["answer"],
            "source": turn["source"],
        }
        for key in metric_buckets:
            val = _get_score(scores, key)
            turn_record[key] = val
            if val is not None:
                metric_buckets[key].append(val)
        evaluated_turns.append(turn_record)

    avg_scores: dict[str, float | None] = {
        key: (sum(vals) / len(vals) if vals else None)
        for key, vals in metric_buckets.items()
    }

    report = save_chat_evaluation(
        chat_id=chat_id,
        chat_title=chat["title"],
        scores=avg_scores,
        turns=evaluated_turns,
        db_path=db_path,
    )
    return report


def _render_metric_cards(
    scores: dict[str, Any],
    samples: int = 0,
) -> None:
    """Render metric summary cards for the selected chat evaluation."""
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
    ]
    columns = st.columns(4)

    for column, metric in zip(columns[:3], metric_names):
        value = _get_score(scores, metric)
        status, status_color = _score_status(value)
        score_text = f"{value:.3f}" if value is not None else "—"
        with column:
            st.markdown(
                f"""
                <div class="vm-eval-card">
                    <div class="vm-eval-lbl">{METRIC_LABELS[metric]}</div>
                    <div class="vm-eval-val">{score_text}</div>
                    <div style="
                        color:{status_color};
                        font-size:12px;
                        font-weight:700;
                    ">
                        {status}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with columns[3]:
        st.markdown(
            f"""
            <div class="vm-eval-card">
                <div class="vm-eval-lbl">Evaluated turns</div>
                <div class="vm-eval-val">{samples}</div>
                <div style="color:#881337;font-size:12px;font-weight:700;">
                    PDF Q&amp;A pairs
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_turns_breakdown(turns: list[dict[str, Any]]) -> None:
    """Render per-question evaluation breakdown for the selected chat."""
    if not turns:
        return

    st.markdown("### Turn-by-turn breakdown")
    rows = []
    for idx, turn in enumerate(turns, start=1):
        f_score = _get_score(turn, "faithfulness")
        r_score = _get_score(turn, "answer_relevancy")
        p_score = _get_score(turn, "context_precision")
        rows.append(
            {
                "#": idx,
                "Question": turn.get("question", ""),
                "Faithfulness": f"{f_score:.3f}"
                if f_score is not None
                else "—",
                "Answer relevancy": (
                    f"{r_score:.3f}" if r_score is not None else "—"
                ),
                "Context precision": (
                    f"{p_score:.3f}" if p_score is not None else "—"
                ),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_all_evaluated_chats() -> None:
    """Render comparison table across all evaluated chats."""
    reports = list_chat_evaluations()
    if not reports:
        return

    st.markdown("### Evaluated chats")
    rows = []
    for rep in reports:
        scores = rep.get("scores") or {}
        f_score = _get_score(scores, "faithfulness")
        r_score = _get_score(scores, "answer_relevancy")
        p_score = _get_score(scores, "context_precision")
        rows.append(
            {
                "Chat": rep.get("chat_title") or rep.get("chat_id"),
                "Turns": rep.get("samples", 0),
                "Faithfulness": f"{f_score:.3f}"
                if f_score is not None
                else "—",
                "Answer relevancy": (
                    f"{r_score:.3f}" if r_score is not None else "—"
                ),
                "Context precision": (
                    f"{p_score:.3f}" if p_score is not None else "—"
                ),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_empty_state(message: str) -> None:
    """Render an informative empty evaluation state."""
    st.markdown(
        f"""
        <div style="
            background:#ffffff;
            border:1px dashed #d9aabb;
            border-radius:16px;
            padding:28px 20px;
            text-align:center;
            margin-top:12px;
        ">
            <div style="color:#881337;font-size:15px;font-weight:750;">
                No evaluation report yet
            </div>
            <div style="
                color:#725e66;
                font-size:12px;
                line-height:1.6;
                max-width:480px;
                margin:8px auto 0;
            ">
                {message}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_evaluation_dashboard(
    retrieval_pipeline=None,
) -> None:
    """Render the per-chat RAGAS evaluation dashboard."""
    with st.container(border=False, key="nl_eval_scroll"):
        _render_evaluation_dashboard_body(retrieval_pipeline)


def _render_evaluation_dashboard_body(
    retrieval_pipeline=None,
) -> None:
    """Render the per-chat RAGAS evaluation dashboard contents."""
    st.markdown(
        """
        <div class="vm-page-header">
            <div class="vm-page-eyebrow">NLP LENS · PER-CHAT AI QUALITY</div>
            <div class="vm-page-title">Chat evaluation.</div>
            <div class="vm-page-description">
                Measure retrieval precision, answer relevancy, and faithfulness
                individually for each PDF conversation.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    saved_chats = list_chats("All")
    if not saved_chats:
        _render_empty_state(
            "Start a chat and ask a question from an uploaded PDF first, "
            "then evaluate that chat here."
        )
        return

    chat_ids = [chat["id"] for chat in saved_chats]
    chat_labels = {
        chat["id"]: f"{chat['title']} ({chat['type'].upper()})"
        for chat in saved_chats
    }

    preferred_id = st.session_state.get("eval_target_chat_id") or (
        st.session_state.get("active_chat_id")
    )
    default_index = (
        chat_ids.index(preferred_id) if preferred_id in chat_ids else 0
    )

    sel_col, btn_col = st.columns([3, 1.3], vertical_alignment="bottom")
    with sel_col:
        selected_chat_id = st.selectbox(
            "Select chat to evaluate",
            options=chat_ids,
            index=default_index,
            format_func=lambda cid: chat_labels.get(cid, cid),
            key="nlp_lens_eval_chat_select",
        )
        st.session_state.eval_target_chat_id = selected_chat_id

    with btn_col:
        run_clicked = st.button(
            "Evaluate this chat",
            type="primary",
            use_container_width=True,
            key="btn_eval_dash",
        )

    if run_clicked:
        with st.spinner("Evaluating all PDF turns in this chat with RAGAS..."):
            try:
                report = evaluate_chat_by_id(
                    selected_chat_id,
                    retrieval_pipeline=retrieval_pipeline,
                )
                st.session_state.current_evaluation = report
                st.session_state.pop("evaluation_error", None)
                st.success("Chat evaluation saved.")
                st.rerun()
            except Exception as exc:
                st.session_state.evaluation_error = str(exc)
                st.error(f"Evaluation could not run: {exc}")

    eval_error = st.session_state.get("evaluation_error")
    if eval_error and not run_clicked:
        st.warning(eval_error)

    report = get_chat_evaluation(selected_chat_id)
    if report is None:
        _render_empty_state(
            f"No saved RAGAS scores for '{chat_labels.get(selected_chat_id)}' "
            "yet. Click 'Evaluate this chat' above to score its PDF answers."
        )
        _render_all_evaluated_chats()
        return

    scores = report.get("scores") or {}
    _render_metric_cards(scores, samples=report.get("samples", 0))
    _render_turns_breakdown(report.get("turns") or [])
    _render_all_evaluated_chats()
