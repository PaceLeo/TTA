import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_b2_oracles import comparison_cells, metrics
from probe_b2_oracles import SegmentProbe, covariance_root, item_folds, moments


class B2OracleTests(unittest.TestCase):
    def test_cluster_cosine_equals_explicit_per_prototype_compensation(self):
        rng = torch.Generator().manual_seed(13)
        bank = torch.randn(12, 6, generator=rng)
        frames = torch.randn(5, 11, 6, generator=rng)
        groups = torch.arange(12) % 3
        theta = torch.randn(3, 6, generator=rng)
        probe = SegmentProbe(frames, bank, {3: groups})
        indices = torch.tensor([1, 3, 4])
        dots = probe.dots.clone()
        x = frames[indices].reshape(-1, 6)
        explicit = F.cosine_similarity(x[:, None, :] - theta[groups], bank, dim=2)
        best, nearest = explicit.max(1)
        _, matched, similarities = probe.match(indices, theta, groups, (theta[groups] * probe.units).sum(1))
        torch.testing.assert_close(similarities.flatten(), best)
        torch.testing.assert_close(matched, nearest)
        scores = probe.shift_scores(indices, theta, groups)
        np.testing.assert_allclose(scores, (1 - best.view(3, 11)).topk(10).values.mean(1), rtol=1e-6)
        mu, counts, _ = probe.shift_stats(indices, theta, groups)
        for k in range(3):
            keep = groups[nearest] == k
            self.assertEqual(counts[k].item(), keep.sum().item())
            torch.testing.assert_close(mu[k], (x[keep] - bank[nearest[keep]]).mean(0))
        self.assertTrue(torch.equal(dots, probe.dots))

    def test_translation_and_affine_recover_known_shift(self):
        bank = 8 * torch.eye(6)
        offset = torch.tensor([0.1, -0.2, 0.2, 0.4, 0.05, -0.5])
        frames = (bank.repeat(2, 1) + offset).expand(5, 12, 6).clone()
        probe = SegmentProbe(frames, bank, {})
        fit, test = torch.arange(4), torch.tensor([4])
        shift, _, change, _ = probe.fit_shift(fit, torch.zeros(1, 6), probe.global_labels, 8, 1e-5)
        torch.testing.assert_close(shift[0], offset)
        self.assertLess(change, 1e-5)
        scores, _ = probe.evaluate(fit, test, 8, 5, 1e-5)
        for method in ("MatchedAffine32", "MeanShift", "GlobalShift"):
            self.assertLess(np.max(np.abs(scores[method])), 2e-6)
        mu, cov = moments(frames, fit)
        x = frames[fit].reshape(-1, 6).double()
        torch.testing.assert_close(mu, x.mean(0))
        # Production uses FP32 per-chunk products and FP64 accumulation.
        torch.testing.assert_close(cov, torch.cov(x.T), rtol=2e-6, atol=5e-6)
        white, color = covariance_root(cov, True), covariance_root(cov, False)
        torch.testing.assert_close(white @ color, torch.eye(6, dtype=torch.float64))

    def test_physical_item_split_and_tied_pair_accounting(self):
        rows = [dict(sample_id=f"s{i % 7}", frame=i) for i in range(40)]
        fold = item_folds(rows, "mint", 2026)
        np.testing.assert_array_equal(fold, item_folds(rows[::-1], "mint", 2026)[::-1])
        self.assertFalse({r["sample_id"] for i,r in enumerate(rows) if fold[i] == 0} &
                         {r["sample_id"] for i,r in enumerate(rows) if fold[i] == 1})
        seg = np.array([0,0,0,0,1,1,1,2,2,2,2,2])
        y = np.array([1,1,0,0,0,0,1,0,0,0,0,1])
        a = np.array([0,2,1,1,0,1,2,2,0,0,1,2])
        b = a[::-1]
        cells = comparison_cells({}, y, seg, dict(Static=a, FeatureEMA=b, OfflineOracle=a))
        self.assertAlmostEqual(sum(r["weighted_gap_pp"] for r in cells), 100*(roc_auc_score(y, a)-roc_auc_score(y,b)))
        self.assertEqual(metrics(np.array([0, 0, 1, 1]), np.array([0., 1., 1., 2.]), 1.)["recall_at_5pct_fpr"], .5)
