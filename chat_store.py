"""SQLite persistence for course chat pages and turns."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChatStore:
    """Store durable, course-scoped conversations in a local SQLite database."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS chat_pages (
                    id TEXT PRIMARY KEY,
                    course_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(course_id, name COLLATE NOCASE)
                );
                CREATE INDEX IF NOT EXISTS idx_chat_pages_course
                    ON chat_pages(course_id, created_at, id);
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id TEXT PRIMARY KEY,
                    page_id TEXT NOT NULL REFERENCES chat_pages(id) ON DELETE CASCADE,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL DEFAULT '',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    use_model_knowledge INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_turns_page
                    ON chat_turns(page_id, created_at, id);
                """
            )
        self.recover_pending_turns()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def list_pages(self, course_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM chat_pages WHERE course_id = ? ORDER BY created_at, id",
                (course_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def create_page(self, course_id: str, name: str = "") -> dict[str, Any]:
        normalized = name.strip()
        now = _now()
        with self._connect() as connection:
            if not normalized:
                existing = {
                    row[0].casefold()
                    for row in connection.execute(
                        "SELECT name FROM chat_pages WHERE course_id = ?", (course_id,)
                    )
                }
                number = 1
                while f"问答页 {number}".casefold() in existing:
                    number += 1
                normalized = f"问答页 {number}"
            page = {
                "id": str(uuid.uuid4()),
                "course_id": course_id,
                "name": normalized,
                "created_at": now,
                "updated_at": now,
            }
            try:
                connection.execute(
                    "INSERT INTO chat_pages (id, course_id, name, created_at, updated_at) "
                    "VALUES (:id, :course_id, :name, :created_at, :updated_at)",
                    page,
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("当前课程中已存在同名问答页。") from exc
        return page

    def get_page(self, page_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM chat_pages WHERE id = ?", (page_id,)).fetchone()
        return dict(row) if row else None

    def list_turns(self, page_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM chat_turns WHERE page_id = ? ORDER BY created_at, id",
                (page_id,),
            ).fetchall()
        turns: list[dict[str, Any]] = []
        for row in rows:
            turn = dict(row)
            turn["sources"] = json.loads(turn.pop("sources_json") or "[]")
            turn["use_model_knowledge"] = bool(turn["use_model_knowledge"])
            turns.append(turn)
        return turns

    def create_pending_turn(self, page_id: str, question: str, use_model_knowledge: bool) -> str:
        turn_id = str(uuid.uuid4())
        now = _now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO chat_turns "
                "(id, page_id, question, use_model_knowledge, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?, ?)",
                (turn_id, page_id, question, int(use_model_knowledge), now, now),
            )
            connection.execute("UPDATE chat_pages SET updated_at = ? WHERE id = ?", (now, page_id))
        return turn_id

    def finish_turn(
        self,
        turn_id: str,
        answer: str,
        sources: list[dict[str, Any]],
        status: str,
    ) -> None:
        if status not in {"answered", "refused", "error", "interrupted"}:
            raise ValueError("无效的问答状态。")
        now = _now()
        with self._connect() as connection:
            result = connection.execute(
                "UPDATE chat_turns SET answer = ?, sources_json = ?, status = ?, updated_at = ? "
                "WHERE id = ?",
                (answer, json.dumps(sources, ensure_ascii=False), status, now, turn_id),
            )
            if result.rowcount != 1:
                raise ValueError("问答记录不存在或已被删除。")
            connection.execute(
                "UPDATE chat_pages SET updated_at = ? "
                "WHERE id = (SELECT page_id FROM chat_turns WHERE id = ?)",
                (now, turn_id),
            )

    def delete_turn(self, turn_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chat_turns WHERE id = ?", (turn_id,))

    def delete_page(self, page_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chat_pages WHERE id = ?", (page_id,))

    def delete_course(self, course_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chat_pages WHERE course_id = ?", (course_id,))

    def recover_pending_turns(self) -> None:
        now = _now()
        with self._connect() as connection:
            connection.execute(
                "UPDATE chat_turns SET status = 'interrupted', "
                "answer = '上次生成未完成。', updated_at = ? WHERE status = 'pending'",
                (now,),
            )

