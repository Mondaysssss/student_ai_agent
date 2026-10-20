"""Tests for page splitting, the boundary between PDF text and stored vectors."""

from __future__ import annotations

import unittest

from config import MAX_CHUNK_SIZE
from rag_engine import CourseRAGEngine


class SplitPageTextValidationTests(unittest.TestCase):
    """Reject settings that would produce empty, negative or unbounded windows."""

    def test_rejects_non_positive_chunk_size(self) -> None:
        for chunk_size in (0, -1, -1024):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaises(ValueError):
                    CourseRAGEngine.split_page_text("text", chunk_size, 0)

    def test_rejects_chunk_size_above_maximum(self) -> None:
        with self.assertRaises(ValueError):
            CourseRAGEngine.split_page_text("text", MAX_CHUNK_SIZE + 1, 0)

    def test_accepts_chunk_size_at_maximum(self) -> None:
        chunks = CourseRAGEngine.split_page_text("a" * MAX_CHUNK_SIZE, MAX_CHUNK_SIZE, 0)
        self.assertEqual(len(chunks), 1)

    def test_rejects_negative_overlap(self) -> None:
        with self.assertRaises(ValueError):
            CourseRAGEngine.split_page_text("text", 128, -1)

    def test_rejects_overlap_equal_to_chunk_size(self) -> None:
        with self.assertRaises(ValueError):
            CourseRAGEngine.split_page_text("text", 128, 128)

    def test_rejects_overlap_above_chunk_size(self) -> None:
        with self.assertRaises(ValueError):
            CourseRAGEngine.split_page_text("text", 128, 200)


class SplitPageTextContentTests(unittest.TestCase):
    """The produced windows must cover the page once, in order, without repeats."""

    def test_empty_and_whitespace_pages_produce_no_chunks(self) -> None:
        for text in ("", "   ", "\n\n\t ", " \r\n "):
            with self.subTest(text=repr(text)):
                self.assertEqual(CourseRAGEngine.split_page_text(text, 128, 16), [])

    def test_short_page_becomes_one_chunk(self) -> None:
        chunks = CourseRAGEngine.split_page_text("linear regression", 128, 16)
        self.assertEqual(chunks, ["linear regression"])

    def test_whitespace_is_collapsed_before_splitting(self) -> None:
        chunks = CourseRAGEngine.split_page_text("  a \n\n b\tc \r\n", 128, 16)
        self.assertEqual(chunks, ["a b c"])

    def test_explicit_windows_with_overlap(self) -> None:
        # stride = 4 - 1 = 3, so each window restarts one character early.
        chunks = CourseRAGEngine.split_page_text("abcdefghij", 4, 1)
        self.assertEqual(chunks, ["abcd", "defg", "ghij"])

    def test_windows_reassemble_the_cleaned_page(self) -> None:
        # Every later window repeats exactly `overlap` characters of its predecessor,
        # so dropping that prefix must reproduce the original text with no gap.
        text = "".join(f"word{index} " for index in range(200))
        for chunk_size, overlap in ((128, 0), (128, 16), (256, 200), (1024, 200)):
            with self.subTest(chunk_size=chunk_size, overlap=overlap):
                chunks = CourseRAGEngine.split_page_text(text, chunk_size, overlap)
                rebuilt = chunks[0] + "".join(chunk[overlap:] for chunk in chunks[1:])
                self.assertEqual(rebuilt, " ".join(text.split()))

    def test_no_window_exceeds_chunk_size(self) -> None:
        text = "x" * 1000
        for chunk_size, overlap in ((128, 0), (128, 127), (333, 200)):
            with self.subTest(chunk_size=chunk_size, overlap=overlap):
                chunks = CourseRAGEngine.split_page_text(text, chunk_size, overlap)
                for chunk in chunks:
                    self.assertLessEqual(len(chunk), chunk_size)
                    self.assertNotEqual(chunk, "")

    def test_page_length_divisible_by_stride_has_no_duplicate_tail(self) -> None:
        # Regression: an end-of-text guard must stop the loop instead of emitting
        # another window that repeats the tail of the page.
        chunks = CourseRAGEngine.split_page_text("abcdefgh", 4, 0)
        self.assertEqual(chunks, ["abcd", "efgh"])
        self.assertEqual(len(chunks), len(set(chunks)))

    def test_overlap_larger_than_half_the_page_still_terminates(self) -> None:
        chunks = CourseRAGEngine.split_page_text("abcdef", 4, 3)
        self.assertEqual(chunks, ["abcd", "bcde", "cdef"])
        self.assertEqual(chunks[-1][-1], "f")


if __name__ == "__main__":
    unittest.main()
