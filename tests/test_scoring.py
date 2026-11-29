from __future__ import annotations

import unittest

import numpy as np
import torch

from cnsr_net_post.analysis import _threshold_for_macro_fpr
from cnsr_net_post.intervention import _paired_bootstrap_interval, _variant_replacements
from cnsr_net_post.model import harmonic_aggregate, make_window_masks, resolve_physical_gpu
from cnsr_net_post.normal_shift import _q95_exchangeability_test
from cnsr_net_post.prompts import create_prompt_ensemble
from cnsr_net_post.sample_size import _category_curves, _sample_sizes, _summarize, _wilson_interval


class PromptAndScoreTests(unittest.TestCase):
    def test_winclip_prompt_template_counts_and_order(self) -> None:
        normal, anomaly = create_prompt_ensemble("bottle")
        self.assertEqual(len(normal), 147)
        self.assertEqual(len(anomaly), 84)
        self.assertEqual(normal[0], "a cropped photo of the bottle.")
        self.assertEqual(anomaly[0], "a cropped photo of the damaged bottle.")

    def test_logit_difference_matches_two_class_softmax(self) -> None:
        image = torch.nn.functional.normalize(torch.tensor([[0.3, -0.8, 0.5]]), dim=-1)
        normal = torch.nn.functional.normalize(torch.tensor([0.1, 0.4, 0.2]), dim=-1)
        anomaly = torch.nn.functional.normalize(torch.tensor([0.7, -0.2, 0.5]), dim=-1)
        temperature = 0.07
        logits = torch.stack([image @ normal, image @ anomaly], dim=-1) / temperature
        anomaly_probability = logits.softmax(dim=-1)[0, 1]
        difference = ((image @ (anomaly - normal)) / temperature).squeeze()
        self.assertTrue(torch.allclose(difference.sigmoid(), anomaly_probability, atol=1e-6))

    def test_window_masks_and_harmonic_map(self) -> None:
        masks = make_window_masks((3, 3), 2)
        self.assertEqual(tuple(masks.shape), (4, 4))
        scores = torch.tensor([[1.0, 0.75, 0.5, 0.25]])
        result = harmonic_aggregate(scores, (3, 3), masks)
        expected = torch.tensor([[[1.0, 0.85714287, 0.75], [0.6666667, 0.48, 0.375], [0.5, 0.3333333, 0.25]]])
        self.assertTrue(torch.allclose(result, expected, atol=1e-6))

    def test_macro_fpr_threshold_gives_near_five_percent(self) -> None:
        first = np.arange(100, dtype=float)
        second = np.arange(100, dtype=float) * 2
        threshold, macro_fpr = _threshold_for_macro_fpr({"a": first, "b": second})
        self.assertTrue(np.isfinite(threshold))
        self.assertLessEqual(abs(macro_fpr - 0.05), 0.011)

    def test_prompt_variants_include_each_other_category_name(self) -> None:
        variants = _variant_replacements("mvtec", ["bottle", "cable", "metal_nut"], {})
        self.assertEqual(variants["bottle"]["other_category__cable"], "cable")
        self.assertEqual(variants["bottle"]["other_category__metal_nut"], "metal nut")
        self.assertEqual(variants["bottle"]["object"], "object")

    def test_paired_bootstrap_preserves_fixed_image_shift(self) -> None:
        baseline = np.asarray([1.0, 2.0, 3.0, 4.0])
        comparison = baseline + 2.0
        rng = np.random.default_rng(11)
        lower, upper = _paired_bootstrap_interval(baseline, comparison, "mean", 0.5, 100, rng)
        self.assertAlmostEqual(lower, 2.0)
        self.assertAlmostEqual(upper, 2.0)

    def test_gpu_1_is_rejected_from_visible_device_mapping(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Physical GPU 1 is excluded"):
            resolve_physical_gpu("cuda:0", visible_devices="1")
        self.assertEqual(resolve_physical_gpu("cuda:0", visible_devices="2"), 2)
        self.assertEqual(resolve_physical_gpu("cpu", visible_devices="1"), None)

    def test_sample_size_curve_uses_independent_test_normals(self) -> None:
        self.assertEqual(_sample_sizes([20, 5, 200, 10], 60), [5, 10, 20])
        values = np.linspace(-1.0, 1.0, 100)
        rows = _category_curves(
            "dataset",
            "category",
            "global",
            values,
            values,
            [10],
            20,
            np.random.default_rng(7),
        )
        self.assertEqual({row["quantile"] for row in rows}, {"q95", "q99"})
        self.assertTrue(all(row["sample_size"] == 10 for row in rows))
        self.assertTrue(all(row["test_normals"] == 100 for row in rows))
        self.assertTrue(all(row["independent_test_fpr_ci95_lower"] <= row["independent_test_fpr_ci95_upper"] for row in rows))
        self.assertTrue(all("threshold_error_criterion_met" in row for row in rows))

    def test_wilson_interval_covers_zero_count_without_degenerate_bounds(self) -> None:
        lower, upper = _wilson_interval(np.asarray([0]), 20)
        self.assertEqual(float(lower[0]), 0.0)
        self.assertGreater(float(upper[0]), 0.0)

    def test_q95_exchangeability_permutation_detects_large_score_shift(self) -> None:
        train = np.zeros(100, dtype=np.float64)
        test = np.ones(20, dtype=np.float64)
        result = _q95_exchangeability_test(
            train,
            test,
            observed_fpr=1.0,
            replicates=1000,
            rng=np.random.default_rng(19),
        )
        self.assertLess(result["q95_test_fpr_exchangeability_permutation_p"], 0.01)

    def test_full_reference_sample_has_zero_threshold_error(self) -> None:
        values = np.linspace(-1.0, 1.0, 100)
        rows = _category_curves(
            "dataset",
            "category",
            "global",
            values,
            values,
            [10, 100],
            20,
            np.random.default_rng(8),
            [10],
        )
        reference_rows = [row for row in rows if row["is_full_reference_sample_size"]]
        self.assertEqual(len(reference_rows), 2)
        self.assertTrue(all(not row["is_base_sample_size"] for row in reference_rows))
        self.assertTrue(all(row["p90_absolute_error_in_train_sd"] == 0.0 for row in reference_rows))

    def test_summary_keeps_sample_sizes_with_zero_category_coverage(self) -> None:
        values = np.linspace(-1.0, 1.0, 100)
        rows = _category_curves(
            "dataset",
            "category",
            "global",
            values,
            values,
            [10],
            20,
            np.random.default_rng(9),
            [10],
        )
        summary = _summarize("dataset", rows, 2, [10, 200])
        zero_coverage = summary["score_types"]["global"]["quantiles"]["q95"][1]
        self.assertEqual(zero_coverage["sample_size"], 200)
        self.assertEqual(zero_coverage["eligible_category_count"], 0)
        self.assertEqual(zero_coverage["eligible_category_coverage"], 0.0)
        self.assertIsNone(zero_coverage["macro_mean_of_category_median_test_fpr"])


if __name__ == "__main__":
    unittest.main()
