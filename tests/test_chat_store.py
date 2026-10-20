"""Tests for the SQLite chat store: page naming, turn lifecycle, cascades."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from chat_store import ChatStore


class ChatStoreTestCase(unittest.TestCase):
    """Give every test its own database file so ordering never leaks between them."""

    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self.db_path = Path(self._temp_dir.name) / "chat_history.sqlite3"
        self.store = ChatStore(self.db_path)

    def reopen(self) -> ChatStore:
        """Open the same database again, the way an app restart would."""
        return ChatStore(self.db_path)


class PageTests(ChatStoreTestCase):
    def test_auto_names_pages_in_order(self) -> None:
        first = self.store.create_page("course-a")
        second = self.store.create_page("course-a", "   ")
        self.assertEqual(first["name"], "问答页 1")
        self.assertEqual(second["name"], "问答页 2")

    def test_auto_naming_skips_names_taken_by_the_user(self) -> None:
        self.store.create_page("course-a", "问答页 1")
        created = self.store.create_page("course-a")
        self.assertEqual(created["name"], "问答页 2")

    def test_keeps_the_name_the_user_typed(self) -> None:
        created = self.store.create_page("course-a", "  期中复习  ")
        self.assertEqual(created["name"], "期中复习")

    def test_rejects_duplicate_name_ignoring_case(self) -> None:
        self.store.create_page("course-a", "Review")
        with self.assertRaises(ValueError):
            self.store.create_page("course-a", "review")

    def test_allows_the_same_name_in_a_different_course(self) -> None:
        self.store.create_page("course-a", "Review")
        created = self.store.create_page("course-b", "Review")
        self.assertEqual(created["name"], "Review")

    def test_lists_only_the_requested_course_oldest_first(self) -> None:
        first = self.store.create_page("course-a", "one")
        second = self.store.create_page("course-a", "two")
        self.store.create_page("course-b", "other")
        listed = [page["name"] for page in self.store.list_pages("course-a")]
        self.assertEqual(listed, ["one", "two"])
        self.assertEqual(
            [page["id"] for page in self.store.list_pages("course-a")],
            [first["id"], second["id"]],
        )

    def test_get_page_returns_none_when_missing(self) -> None:
        self.assertIsNone(self.store.get_page("does-not-exist"))

    def test_pages_survive_reopening_the_database(self) -> None:
        created = self.store.create_page("course-a", "复习")
        self.assertEqual(self.reopen().get_page(created["id"])["name"], "复习")


class TurnTests(ChatStoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.page = self.store.create_page("course-a", "问答页")
        self.page_id = self.page["id"]

    def test_new_turn_starts_pending(self) -> None:
        turn_id = self.store.create_pending_turn(self.page_id, "什么是线性回归？", False)
        [turn] = self.store.list_turns(self.page_id)
        self.assertEqual(turn["id"], turn_id)
        self.assertEqual(turn["status"], "pending")
        self.assertEqual(turn["answer"], "")
        self.assertFalse(turn["use_model_knowledge"])

    def test_finish_turn_stores_answer_sources_and_mode(self) -> None:
        turn_id = self.store.create_pending_turn(self.page_id, "问题", True)
        sources = [
            {"file_name": "02_线性回归.pdf", "page_number": 3},
            {"file_name": "02_线性回归.pdf", "page_number": 7},
        ]
        self.store.finish_turn(turn_id, "回答内容", sources, "answered")

        [turn] = self.store.list_turns(self.page_id)
        self.assertEqual(turn["status"], "answered")
        self.assertEqual(turn["answer"], "回答内容")
        self.assertEqual(turn["sources"], sources)
        self.assertTrue(turn["use_model_knowledge"])
        self.assertNotIn("sources_json", turn)

    def test_finish_turn_accepts_every_documented_status(self) -> None:
        for status in ("answered", "refused", "error", "interrupted"):
            with self.subTest(status=status):
                turn_id = self.store.create_pending_turn(self.page_id, status, False)
                self.store.finish_turn(turn_id, status, [], status)
                turn = next(t for t in self.store.list_turns(self.page_id) if t["id"] == turn_id)
                self.assertEqual(turn["status"], status)

    def test_finish_turn_rejects_unknown_status(self) -> None:
        turn_id = self.store.create_pending_turn(self.page_id, "问题", False)
        with self.assertRaises(ValueError):
            self.store.finish_turn(turn_id, "回答", [], "finished")

    def test_finish_turn_rejects_missing_turn(self) -> None:
        with self.assertRaises(ValueError):
            self.store.finish_turn("does-not-exist", "回答", [], "answered")

    def test_turns_are_listed_oldest_first_and_isolated_per_page(self) -> None:
        other_page = self.store.create_page("course-a", "另一页")["id"]
        first = self.store.create_pending_turn(self.page_id, "第一个", False)
        second = self.store.create_pending_turn(self.page_id, "第二个", False)
        self.store.create_pending_turn(other_page, "别的页", False)

        self.assertEqual(
            [turn["id"] for turn in self.store.list_turns(self.page_id)],
            [first, second],
        )
        self.assertEqual(len(self.store.list_turns(other_page)), 1)

    def test_delete_turn_removes_only_that_turn(self) -> None:
        kept = self.store.create_pending_turn(self.page_id, "保留", False)
        removed = self.store.create_pending_turn(self.page_id, "删除", False)
        self.store.delete_turn(removed)
        self.assertEqual([turn["id"] for turn in self.store.list_turns(self.page_id)], [kept])

    def test_turns_reject_unknown_page(self) -> None:
        with self.assertRaises(Exception):
            self.store.create_pending_turn("no-such-page", "孤儿问题", False)


class RecoveryTests(ChatStoreTestCase):
    def test_restart_marks_abandoned_pending_turn_as_interrupted(self) -> None:
        page_id = self.store.create_page("course-a", "问答页")["id"]
        turn_id = self.store.create_pending_turn(page_id, "应用崩溃时的问题", False)

        [turn] = self.reopen().list_turns(page_id)
        self.assertEqual(turn["id"], turn_id)
        self.assertEqual(turn["status"], "interrupted")
        self.assertEqual(turn["answer"], "上次生成未完成。")

    def test_restart_leaves_finished_turns_untouched(self) -> None:
        page_id = self.store.create_page("course-a", "问答页")["id"]
        turn_id = self.store.create_pending_turn(page_id, "已完成的问题", False)
        self.store.finish_turn(turn_id, "已经回答", [], "answered")

        [turn] = self.reopen().list_turns(page_id)
        self.assertEqual(turn["status"], "answered")
        self.assertEqual(turn["answer"], "已经回答")


class DeleteCascadeTests(ChatStoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.page_id = self.store.create_page("course-a", "问答页")["id"]
        self.turn_id = self.store.create_pending_turn(self.page_id, "会被级联删除", False)

    def test_delete_page_removes_its_turns(self) -> None:
        self.store.delete_page(self.page_id)
        self.assertIsNone(self.store.get_page(self.page_id))
        self.assertEqual(self.store.list_turns(self.page_id), [])

    def test_delete_course_removes_pages_and_turns_of_that_course_only(self) -> None:
        kept_page = self.store.create_page("course-b", "保留页")["id"]
        kept_turn = self.store.create_pending_turn(kept_page, "保留的问题", False)

        self.store.delete_course("course-a")

        self.assertEqual(self.store.list_pages("course-a"), [])
        self.assertEqual(self.store.list_turns(self.page_id), [])
        self.assertEqual([page["id"] for page in self.store.list_pages("course-b")], [kept_page])
        self.assertEqual([turn["id"] for turn in self.store.list_turns(kept_page)], [kept_turn])

    def test_deleting_missing_records_is_harmless(self) -> None:
        self.store.delete_turn("does-not-exist")
        self.store.delete_page("does-not-exist")
        self.store.delete_course("does-not-exist")
        self.assertEqual(len(self.store.list_pages("course-a")), 1)


if __name__ == "__main__":
    unittest.main()
