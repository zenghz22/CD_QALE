"""Tests for routed-frame visualization selection semantics."""

import unittest

from inference.pipeline import GOPResult
from inference.router_visualize import (
    select_aks_frame_specs,
    select_routed_frame_specs,
    select_uniform_frame_specs,
)


class RouterVisualizeTests(unittest.TestCase):
    def test_uniform_selection_has_exact_budget_and_chronology(self):
        specs = select_uniform_frame_specs(frame_count=100, fps=10.0, frame_budget=20)
        self.assertEqual(len(specs), 20)
        self.assertEqual([spec.frame_idx for spec in specs], sorted(spec.frame_idx for spec in specs))
        self.assertTrue(all(spec.source == "uniform_sparse" for spec in specs))

    def test_routed_selection_keeps_high_score_budget_but_restores_chronology(self):
        # Inputs are in Router score order, deliberately not temporal order.
        gops = [
            GOPResult(gop_idx=8, start_sec=8.0, end_sec=9.0, score=0.9),
            GOPResult(gop_idx=1, start_sec=1.0, end_sec=2.0, score=0.8),
            GOPResult(gop_idx=5, start_sec=5.0, end_sec=6.0, score=0.7),
        ]
        specs = select_routed_frame_specs(
            gops,
            frame_count=100,
            fps=10.0,
            frame_budget=3,
        )
        self.assertEqual([spec.frame_idx for spec in specs], [10, 50, 80])
        self.assertEqual([spec.router_score for spec in specs], [0.8, 0.7, 0.9])
        self.assertEqual([spec.router_rank for spec in specs], [2, 3, 1])

    def test_routed_selection_respects_frame_budget(self):
        gops = [
            GOPResult(gop_idx=index, start_sec=float(index), end_sec=float(index + 1), score=1 - index / 10)
            for index in range(6)
        ]
        specs = select_routed_frame_specs(
            gops,
            frame_count=100,
            fps=10.0,
            frame_budget=4,
        )
        self.assertLessEqual(len(specs), 4)
        self.assertEqual(len({spec.frame_idx for spec in specs}), len(specs))

    def test_aks_flat_scores_fall_back_to_temporal_coverage(self):
        specs = select_aks_frame_specs(
            frame_indices=list(range(8)),
            scores=[0.5] * 8,
            video_fps=1.0,
            frame_budget=4,
            t1=0.8,
            t2=-100.0,
            max_depth=5,
        )
        self.assertEqual([spec.frame_idx for spec in specs], [0, 2, 4, 6])
        self.assertTrue(all(spec.aks_depth == 2 for spec in specs))

    def test_aks_semantic_peak_can_stop_recursion(self):
        specs = select_aks_frame_specs(
            frame_indices=list(range(8)),
            scores=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            video_fps=1.0,
            frame_budget=4,
            t1=0.2,
            t2=-100.0,
            max_depth=5,
        )
        self.assertEqual(len(specs), 4)
        self.assertEqual([spec.frame_idx for spec in specs], [0, 1, 2, 7])
        self.assertTrue(all(spec.aks_depth == 0 for spec in specs))

    def test_aks_adapts_original_power_of_two_budget_to_twenty_frames(self):
        specs = select_aks_frame_specs(
            frame_indices=list(range(100)),
            scores=[0.5] * 100,
            video_fps=1.0,
            frame_budget=20,
            t1=0.8,
            t2=-100.0,
            max_depth=5,
        )
        self.assertEqual(len(specs), 20)
        self.assertEqual([spec.frame_idx for spec in specs], sorted(spec.frame_idx for spec in specs))


if __name__ == "__main__":
    unittest.main()