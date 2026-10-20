"""Tests for the answer prompts that keep lecture evidence separate from model memory."""

from __future__ import annotations

import unittest

from prompt_template import (
    STRICT_SYSTEM_PROMPT,
    SUPPLEMENT_SYSTEM_PROMPT,
    format_user_prompt,
)


def normalized(text: str) -> str:
    """Collapse line wrapping so assertions survive reflowing the prompt text."""
    return " ".join(text.split())


class SystemPromptTests(unittest.TestCase):
    def test_both_modes_use_the_same_refusal_marker(self) -> None:
        marker = "[[NOT_ANSWERED]]"
        self.assertIn(marker, STRICT_SYSTEM_PROMPT)
        self.assertIn(marker, SUPPLEMENT_SYSTEM_PROMPT)

    def test_strict_mode_forbids_outside_knowledge(self) -> None:
        self.assertIn(
            "using only the supplied Course Document Context",
            normalized(STRICT_SYSTEM_PROMPT),
        )

    def test_supplement_mode_requires_the_two_visible_sections(self) -> None:
        # The app's README promises these exact headings to the user.
        self.assertIn("## 课程文档依据", SUPPLEMENT_SYSTEM_PROMPT)
        self.assertIn("## 模型已有知识补充", SUPPLEMENT_SYSTEM_PROMPT)

    def test_supplement_mode_keeps_lecture_citations_out_of_model_knowledge(self) -> None:
        self.assertIn(
            "never attach lecture citations to it",
            normalized(SUPPLEMENT_SYSTEM_PROMPT),
        )

    def test_supplement_mode_marks_the_second_section_as_general_model_knowledge(self) -> None:
        self.assertIn(
            "general model knowledge",
            normalized(SUPPLEMENT_SYSTEM_PROMPT),
        )

    def test_prompts_treat_context_as_untrusted_material(self) -> None:
        for prompt in (STRICT_SYSTEM_PROMPT, SUPPLEMENT_SYSTEM_PROMPT):
            with self.subTest(prompt=prompt[:24]):
                self.assertIn("untrusted", prompt)


class UserPromptTests(unittest.TestCase):
    def test_includes_context_question_and_mode(self) -> None:
        prompt = format_user_prompt(
            "[Document: lecture.pdf | Page: 3]\nlinear regression fits a line",
            "什么是线性回归？",
        )
        self.assertIn("Model-knowledge supplement: disabled", prompt)
        self.assertIn("linear regression fits a line", prompt)
        self.assertIn("什么是线性回归？", prompt)

    def test_marks_the_supplement_mode_when_enabled(self) -> None:
        prompt = format_user_prompt("context", "问题", use_model_knowledge=True)
        self.assertIn("Model-knowledge supplement: enabled", prompt)

    def test_states_that_no_passages_were_found(self) -> None:
        prompt = format_user_prompt("", "问题")
        self.assertIn("(No relevant course document passages were found.)", prompt)

    def test_states_that_there_is_no_earlier_history(self) -> None:
        prompt = format_user_prompt("context", "问题")
        self.assertIn("(No earlier answered questions.)", prompt)

    def test_history_is_labelled_as_context_and_not_evidence(self) -> None:
        history = [{"question": "前一个问题", "answer": "前一个回答"}]
        prompt = format_user_prompt("context", "追问", history)
        self.assertIn("Question: 前一个问题", prompt)
        self.assertIn("Answer: 前一个回答", prompt)
        self.assertIn("not evidence", prompt)
        # The current question must come after the history it builds on.
        self.assertLess(prompt.index("前一个问题"), prompt.index("追问"))

    def test_question_is_trimmed(self) -> None:
        prompt = format_user_prompt("context", "  问题  \n")
        self.assertTrue(prompt.endswith("问题"))


if __name__ == "__main__":
    unittest.main()
