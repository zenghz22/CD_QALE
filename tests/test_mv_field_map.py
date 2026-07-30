"""Regression tests for the vectorized GOP motion-field aggregation."""

import unittest

import numpy as np

from data.bitstream_parser import compute_mv_field_map


def reference_compute_mv_field_map(gop_frames, field_h=16, field_w=9):
    """Pre-vectorization implementation retained only as a test oracle."""
    max_mag_map = np.zeros((field_h, field_w), dtype=np.float32)
    dominant_dx = np.zeros((field_h, field_w), dtype=np.float32)
    dominant_dy = np.zeros((field_h, field_w), dtype=np.float32)

    for frame in gop_frames:
        if frame["frame_type"] not in ("P", "B"):
            continue
        mvs = frame["mvs"]
        if len(mvs) == 0:
            continue

        motion_x = mvs[:, 2] - mvs[:, 0]
        motion_y = mvs[:, 3] - mvs[:, 1]
        magnitude = np.sqrt(motion_x ** 2 + motion_y ** 2)
        n_blocks = len(mvs)
        n_cols_est = max(1, int(np.sqrt(n_blocks * 16 / 9)))
        n_rows_est = max(1, n_blocks // n_cols_est)

        for idx in range(min(n_blocks, n_rows_est * n_cols_est)):
            row = idx // n_cols_est
            col = idx % n_cols_est
            grid_row = min(int(row * field_h / max(n_rows_est, 1)), field_h - 1)
            grid_col = min(int(col * field_w / max(n_cols_est, 1)), field_w - 1)
            if magnitude[idx] > max_mag_map[grid_row, grid_col]:
                max_mag_map[grid_row, grid_col] = magnitude[idx]
                dominant_dx[grid_row, grid_col] = motion_x[idx]
                dominant_dy[grid_row, grid_col] = motion_y[idx]

    max_value = max(max_mag_map.max(), 1e-8)
    return np.stack(
        [dominant_dx / max_value, dominant_dy / max_value], axis=0
    ).astype(np.float32)


def make_frame(frame_type, mvs):
    return {"frame_type": frame_type, "mvs": np.asarray(mvs, dtype=np.float32)}


class ComputeMVFieldMapTests(unittest.TestCase):
    def assert_matches_reference(self, frames, field_h=16, field_w=9):
        expected = reference_compute_mv_field_map(frames, field_h, field_w)
        actual = compute_mv_field_map(frames, field_h, field_w)
        np.testing.assert_array_equal(actual, expected)

    def test_empty_and_intra_frames(self):
        self.assert_matches_reference(
            [
                make_frame("I", []),
                make_frame("P", []),
                make_frame("B", []),
            ]
        )

    def test_mixed_frame_types_and_zero_motion(self):
        self.assert_matches_reference(
            [
                make_frame("I", [[0, 0, 100, 100]]),
                make_frame("P", [[0, 0, 0, 0], [1, 1, 4, 5]]),
                make_frame("B", [[2, 2, -3, 7], [5, 1, 8, 1]]),
            ],
            field_h=4,
            field_w=3,
        )

    def test_tied_magnitudes_keep_first_mv(self):
        # All four blocks map to a single cell. The first block must win ties.
        self.assert_matches_reference(
            [
                make_frame(
                    "P",
                    [[0, 0, 3, 4], [0, 0, 4, 3], [0, 0, 0, 5], [0, 0, 5, 0]],
                )
            ],
            field_h=1,
            field_w=1,
        )

    def test_randomized_gops_match_reference(self):
        generator = np.random.default_rng(20260724)
        for n_blocks in (1, 2, 7, 16, 37, 144, 511):
            frames = [make_frame("I", [])]
            for frame_type in ("P", "B", "P"):
                source = generator.normal(size=(n_blocks, 2)).astype(np.float32)
                destination = source + generator.normal(
                    size=(n_blocks, 2)
                ).astype(np.float32)
                frames.append(make_frame(frame_type, np.hstack([source, destination])))
            self.assert_matches_reference(frames, field_h=7, field_w=5)


if __name__ == "__main__":
    unittest.main()