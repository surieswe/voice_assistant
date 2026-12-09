"""SQLite persistence layer for NLP Lens chats, messages, and documents."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/nlp_lens.db")


def _utc_now() -> str:
    """Return an ISO-8601 UTC timestamp with microsecond precision."""
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the SQLite tables if they do not exist yet."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                type TEXT NOT NULL DEFAULT 'nlp'
                    CHECK (type IN ('nlp', 'pdf')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                source TEXT CHECK (source IN ('pdf', 'nlp') OR source IS NULL),
                page_refs TEXT NOT NULL DEFAULT '[]',
                citations_json TEXT NOT NULL DEFAULT '[]',
                contexts_json TEXT NOT NULL DEFAULT '[]',
                is_voice INTEGER NOT NULL DEFAULT 0,
                audio_path TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats (id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                path TEXT NOT NULL,
                file_hash TEXT NOT NULL DEFAULT '',
                file_size INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'ready',
                in_use INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_evaluations (
                chat_id TEXT PRIMARY KEY,
                chat_title TEXT NOT NULL DEFAULT '',
                samples INTEGER NOT NULL DEFAULT 0,
                faithfulness REAL,
                answer_relevancy REAL,
                context_precision REAL,
                context_recall REAL,
                turns_json TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats (id) ON DELETE CASCADE
            );
            """
        )
        conn.commit()


def format_chat_title(first_question: str) -> str:
    """Build a chat title from the first question, trimmed to 30 characters."""
    cleaned = " ".join((first_question or "").strip().split())
    if not cleaned:
        return "New chat"
    return cleaned[:30].rstrip()


def ensure_chat(
    chat_id: str,
    first_question: str,
    chat_type: str = "nlp",
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Create a chat record if missing and return the stored chat row."""
    init_db(db_path)
    now = _utc_now()
    normalized_type = "pdf" if chat_type == "pdf" else "nlp"
    title = format_chat_title(first_question)

    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO chats (id, title, type, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (chat_id, title, normalized_type, now, now),
            )
            conn.commit()
        row = conn.execute(
            "SELECT * FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
    return dict(row)


def get_chat(
    chat_id: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch one chat by ID."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def list_chats(
    chat_filter: str = "All",
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return saved chats (with at least one message), newest first."""
    init_db(db_path)
    normalized = (chat_filter or "All").strip().lower()
    where_clause = ""
    params: tuple[Any, ...] = ()
    if normalized in {"nlp", "pdf"}:
        where_clause = "WHERE c.type = ?"
        params = (normalized,)

    query = f"""
        SELECT
            c.id,
            c.title,
            c.type,
            c.created_at,
            c.updated_at,
            COUNT(m.id) AS message_count
        FROM chats c
        INNER JOIN messages m ON m.chat_id = c.id
        {where_clause}
        GROUP BY c.id
        ORDER BY c.updated_at DESC, c.created_at DESC
    """
    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def delete_chat(
    chat_id: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> bool:
    """Delete a chat and all of its messages."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        cursor = conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        conn.commit()
        return cursor.rowcount > 0


def add_message(
    chat_id: str,
    role: str,
    content: str,
    *,
    source: str | None = None,
    page_refs: list[Any] | None = None,
    citations: list[dict[str, Any]] | None = None,
    contexts: list[str] | None = None,
    is_voice: bool = False,
    audio_path: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Append a message to a chat, creating/updating the parent chat row."""
    init_db(db_path)
    now = _utc_now()
    msg_id = uuid.uuid4().hex
    clean_source = source if source in {"pdf", "nlp"} else None
    serialized_pages = json.dumps(page_refs or [])
    serialized_citations = json.dumps(citations or [])
    serialized_contexts = json.dumps(contexts or [])

    with _connect(db_path) as conn:
        chat_row = conn.execute(
            "SELECT * FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
        if chat_row is None:
            title = format_chat_title(
                content if role == "user" else "New chat"
            )
            initial_type = "pdf" if clean_source == "pdf" else "nlp"
            conn.execute(
                """
                INSERT INTO chats (id, title, type, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (chat_id, title, initial_type, now, now),
            )
        else:
            next_type = (
                "pdf"
                if (chat_row["type"] == "pdf" or clean_source == "pdf")
                else "nlp"
            )
            next_title = chat_row["title"]
            if next_title == "New chat" and role == "user" and content.strip():
                next_title = format_chat_title(content)
            conn.execute(
                """
                UPDATE chats
                SET title = ?, type = ?, updated_at = ?
                WHERE id = ?
                """,
                (next_title, next_type, now, chat_id),
            )

        conn.execute(
            """
            INSERT INTO messages (
                id, chat_id, role, content, source, page_refs,
                citations_json, contexts_json, is_voice, audio_path, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg_id,
                chat_id,
                role,
                content,
                clean_source,
                serialized_pages,
                serialized_citations,
                serialized_contexts,
                1 if is_voice else 0,
                audio_path,
                now,
            ),
        )
        conn.commit()

    return {
        "id": msg_id,
        "chat_id": chat_id,
        "role": role,
        "content": content,
        "source": clean_source,
        "page_refs": list(page_refs or []),
        "citations": list(citations or []),
        "contexts": list(contexts or []),
        "is_voice": bool(is_voice),
        "audio_path": audio_path,
        "created_at": now,
    }


def get_messages(
    chat_id: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Load all messages for a chat in chronological order."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM messages
            WHERE chat_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (chat_id,),
        ).fetchall()

    messages: list[dict[str, Any]] = []
    for row in rows:
        try:
            page_refs = json.loads(row["page_refs"] or "[]")
        except json.JSONDecodeError:
            page_refs = []
        try:
            citations = json.loads(row["citations_json"] or "[]")
        except json.JSONDecodeError:
            citations = []
        try:
            contexts = json.loads(row["contexts_json"] or "[]")
        except json.JSONDecodeError:
            contexts = []

        messages.append(
            {
                "id": row["id"],
                "chat_id": row["chat_id"],
                "role": row["role"],
                "content": row["content"],
                "source": row["source"],
                "page_refs": page_refs,
                "citations": citations,
                "contexts": contexts,
                "is_voice": bool(row["is_voice"]),
                "audio_path": row["audio_path"],
                "created_at": row["created_at"],
            }
        )
    return messages


def upsert_document(
    doc_id: str,
    filename: str,
    path: str,
    *,
    file_hash: str = "",
    file_size: int = 0,
    status: str = "ready",
    in_use: bool = True,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert or update a document metadata record."""
    init_db(db_path)
    now = _utc_now()
    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, path, file_hash,
                    file_size, status, in_use, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    path,
                    file_hash,
                    int(file_size),
                    status,
                    1 if in_use else 0,
                    now,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE documents
                SET filename = ?, path = ?, file_hash = ?,
                    file_size = ?, status = ?, in_use = ?
                WHERE id = ?
                """,
                (
                    filename,
                    path,
                    file_hash,
                    int(file_size),
                    status,
                    1 if in_use else 0,
                    doc_id,
                ),
            )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
    return _doc_row_to_dict(row)


def _doc_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite documents row to a typed dictionary."""
    return {
        "id": row["id"],
        "filename": row["filename"],
        "path": row["path"],
        "file_hash": row["file_hash"],
        "file_size": int(row["file_size"] or 0),
        "status": row["status"],
        "in_use": bool(row["in_use"]),
        "created_at": row["created_at"],
    }


def list_documents(
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return all tracked documents ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM documents
            ORDER BY created_at DESC, rowid DESC
            """
        ).fetchall()
    return [_doc_row_to_dict(row) for row in rows]


def get_document_by_hash(
    file_hash: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Return an existing document matching a SHA-256 hash, if any."""
    if not file_hash:
        return None
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE file_hash = ?",
            (file_hash,),
        ).fetchone()
    return _doc_row_to_dict(row) if row is not None else None


def set_document_in_use(
    doc_id: str,
    in_use: bool,
    db_path: Path = DEFAULT_DB_PATH,
) -> bool:
    """Update the in_use toggle for a document."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "UPDATE documents SET in_use = ? WHERE id = ?",
            (1 if in_use else 0, doc_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def delete_document_record(
    doc_id: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Delete and return a document record."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if row is None:
            return None
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        conn.commit()
    return _doc_row_to_dict(row)


def get_in_use_doc_ids(
    db_path: Path = DEFAULT_DB_PATH,
) -> list[str]:
    """Return IDs of all documents currently toggled In use."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id
            FROM documents
            WHERE in_use = 1 AND status = 'ready'
            ORDER BY created_at DESC, rowid DESC
            """
        ).fetchall()
    return [row["id"] for row in rows]


def _eval_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite chat_evaluations row to a report dictionary."""
    try:
        turns = json.loads(row["turns_json"] or "[]")
    except json.JSONDecodeError:
        turns = []
    return {
        "chat_id": row["chat_id"],
        "chat_title": row["chat_title"],
        "samples": int(row["samples"] or 0),
        "scores": {
            "faithfulness": row["faithfulness"],
            "answer_relevancy": row["answer_relevancy"],
            "context_precision": row["context_precision"],
            "context_recall": row["context_recall"],
        },
        "turns": turns,
        "updated_at": row["updated_at"],
    }


def save_chat_evaluation(
    chat_id: str,
    chat_title: str,
    scores: dict[str, float | None],
    turns: list[dict[str, Any]],
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Persist per-chat RAGAS evaluation scores and turn breakdown."""
    init_db(db_path)
    now = _utc_now()
    samples = len(turns)
    turns_json = json.dumps(turns)
    faithfulness = scores.get("faithfulness")
    answer_relevancy = scores.get("answer_relevancy")
    context_precision = scores.get("context_precision")
    context_recall = scores.get("context_recall")

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chat_evaluations (
                chat_id, chat_title, samples, faithfulness,
                answer_relevancy, context_precision, context_recall,
                turns_json, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                chat_title = excluded.chat_title,
                samples = excluded.samples,
                faithfulness = excluded.faithfulness,
                answer_relevancy = excluded.answer_relevancy,
                context_precision = excluded.context_precision,
                context_recall = excluded.context_recall,
                turns_json = excluded.turns_json,
                updated_at = excluded.updated_at
            """,
            (
                chat_id,
                chat_title,
                samples,
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
                turns_json,
                now,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM chat_evaluations WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
    return _eval_row_to_dict(row)


def get_chat_evaluation(
    chat_id: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch the saved evaluation report for a specific chat."""
    if not chat_id:
        return None
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM chat_evaluations WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
    return _eval_row_to_dict(row) if row is not None else None


def list_chat_evaluations(
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return all saved per-chat evaluations ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM chat_evaluations
            ORDER BY updated_at DESC, rowid DESC
            """
        ).fetchall()
    return [_eval_row_to_dict(row) for row in rows]
