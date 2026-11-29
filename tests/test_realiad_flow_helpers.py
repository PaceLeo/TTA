from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_realiad_drift_streams import _bounded_exposure, _linear_factor  # noqa: E402
from eval_realiad_flows import _target_vs_normal_auc  # noqa: E402


class RealiADFlowHelperTests(unittest.TestCase):
    def test_b1_schedule_preserves_segments_and_step(self) -> None:
        settings = {
            "stable_frames": [0, 200],
            "drift_frames": [200, 600],
            "drift_factor_start": 1.0,
            "drift_factor_end": 0.7,
            "post_step_factor": 1.25,
        }
        self.assertEqual(_linear_factor(199, settings), (1.0, "stable"))
        self.assertEqual(_linear_factor(200, settings), (1.0, "linear_drift"))
        self.assertEqual(_linear_factor(599, settings), (0.7, "linear_drift"))
        self.assertEqual(_linear_factor(600, settings), (1.25, "post_step"))

    def test_bounded_exposure_stays_in_range_without_new_white_clipping(self) -> None:
        pixels = np.asarray([[[0, 100, 200], [255, 255, 255]]], dtype=np.uint8)
        darkened = _bounded_exposure(pixels, 0.7)
        brightened = _bounded_exposure(pixels, 1.25)
        self.assertTrue(np.all((darkened >= 0) & (darkened <= 255)))
        self.assertTrue(np.all((brightened >= 0) & (brightened <= 255)))
        self.assertEqual(int(np.count_nonzero(brightened == 255)), int(np.count_nonzero(pixels == 255)))
        self.assertEqual(int(darkened[0, 0, 1]), 70)

    def test_target_auc_compares_only_target_class_with_normals(self) -> None:
        labels = np.asarray([0, 1, 1, 0], dtype=np.int64)
        classes = np.asarray(["OK", "target", "other", "OK"], dtype=object)
        scores = np.asarray([0.1, 0.9, 100.0, 0.2])
        auc = _target_vs_normal_auc(labels, classes, scores, 0, 4, "target")
        self.assertEqual(auc, 1.0)


if __name__ == "__main__":
    unittest.main()
