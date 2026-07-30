"""Tests for MLVU multiple-choice prompt and prediction parsing helpers."""

import unittest

from scripts.mlvu_llava_onevision_accuracy import (
    answer_to_index,
    build_multiple_choice_prompt,
    parse_choice_prediction,
)
from scripts.mlvu_llava_onevision_benchmark import select_video_frame_indices


CHOICES = ["Red", "Blue", "Yellow", "White"]


class MLVUAccuracyHelperTests(unittest.TestCase):
    def test_prompt_contains_labeled_choices_and_strict_instruction(self):
        prompt = build_multiple_choice_prompt("What color?", CHOICES)
        self.assertIn("(A) Red", prompt)
        self.assertIn("(D) White", prompt)
        self.assertIn("Reply with only one uppercase option letter", prompt)

    def test_answer_text_and_letter_resolve_to_choice_index(self):
        self.assertEqual(answer_to_index("Yellow", CHOICES), 2)
        self.assertEqual(answer_to_index("c", CHOICES), 2)

    def test_letter_parser_accepts_common_deterministic_outputs(self):
        for output in ("B", "(B)", "Answer: B", "Assistant: B"):
            index, status = parse_choice_prediction(output, CHOICES)
            self.assertEqual(index, 1, output)
            self.assertTrue(status.startswith("letter"), output)

    def test_parser_has_conservative_text_fallback_and_rejects_ambiguity(self):
        self.assertEqual(parse_choice_prediction("Red", CHOICES), (0, "choice_text_exact"))
        self.assertEqual(parse_choice_prediction("A or B", CHOICES), (None, "unparsed"))


    def test_routed_indices_preserve_budget_priority_then_restore_time_order(self):
        indices = select_video_frame_indices(
            frame_count=12,
            fps=1.0,
            max_frames=3,
            segments=[(8.0, 10.0), (0.0, 2.0), (4.0, 6.0)],
        )
        self.assertEqual(indices, [0, 4, 8])

    def test_routed_indices_are_unique_and_within_budget(self):
        indices = select_video_frame_indices(
            frame_count=20,
            fps=1.0,
            max_frames=4,
            segments=[(2.0, 5.0), (2.0, 5.0), (10.0, 12.0)],
        )
        self.assertEqual(indices, sorted(set(indices)))
        self.assertLessEqual(len(indices), 4)


if __name__ == "__main__":
    unittest.main()