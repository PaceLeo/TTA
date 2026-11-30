import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_b2_forward import ForwardSegment, p0_bases, ridge_fit
from cnsr_net_post.forward_alignment import OursV2Affine, OursV2Cluster


class ForwardGateTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(920)
        self.p0 = torch.randn(23, 8, generator=rng)
        self.f = torch.randn(4, 13, 8, generator=rng)
        self.basis, self.axes = p0_bases(self.p0, 3, ranks=(2, 4), k=3)

    def test_scores_are_exact_forward_cosines_and_inputs_stay_frozen(self):
        base, f = self.p0.clone(), self.f.clone()
        probe = ForwardSegment(self.f, self.p0)
        coef = torch.arange(40).reshape(5, 8).float() / 17
        design = self.basis["PCA4"]
        ix = torch.tensor([0, 2, 3])
        j, score = probe.match(ix, design, coef)
        bank = base + coef[0] + design @ coef[1:]
        cos, expected = (F.normalize(f[ix], dim=2) @ F.normalize(bank, dim=1).T).max(2)
        torch.testing.assert_close(j, expected)
        torch.testing.assert_close(score, (1 - cos).topk(10, dim=1).values.mean(1))
        self.assertTrue(torch.equal(f, self.f))
        self.assertTrue(torch.equal(base, self.p0))
        _, _, vt = torch.linalg.svd((base-base.mean(0)).double(), full_matrices=False)
        torch.testing.assert_close(self.axes @ self.axes.T, (vt[:4].T @ vt[:4]).float())

    def test_ridge_regression_on_matched_prototypes_and_unpenalized_intercept(self):
        design = self.basis["PCA4"]
        j = torch.arange(46).reshape(2, 23) % len(self.p0)
        shift = torch.arange(8).float() - 4
        f = self.p0[j] + shift
        ix = torch.tensor([0, 1])
        coef = ridge_fit(self.p0, design, f, ix, j, 5)
        torch.testing.assert_close(coef[0], shift)
        torch.testing.assert_close(coef[1:], torch.zeros_like(coef[1:]), atol=1e-6, rtol=0)
        y = (self.f[:2] - self.p0[j[:, :13]]).reshape(-1, 8).double()
        x = F.pad(design[j[:, :13]].reshape(-1, 4).double(), (1, 0), value=1)
        penalty = torch.diag(torch.tensor([0, 1, 1, 1, 1], dtype=x.dtype)) * len(y) * .03
        expected = torch.linalg.solve(x.T @ x + penalty, x.T @ y).float()
        new = ridge_fit(self.p0, design, self.f, ix, j[:, :13], .03)
        torch.testing.assert_close(expected, new, atol=1e-5, rtol=1e-5)

    def test_online_order_and_discounted_sufficient_statistics(self):
        for cls in (OursV2Affine, OursV2Cluster):
            for gamma in (.95, .97):
                model = cls(gamma=gamma, rank=4, seed=2026, top_k=2)
                model.init_from_p0(self.p0[None])
                identity = model.unit_bank.clone()
                fixed_design = model.design.clone()
                h_hist = [fixed_design.double()]
                y_hist = [torch.zeros_like(self.p0, dtype=torch.float64)]
                weights = [1.]
                model.predict(self.f[3])
                self.assertTrue(torch.equal(model.unit_bank, identity))
                for frame in self.f[:3]:
                    nearest_score, nearest = (F.normalize(frame, dim=1) @ model.unit_bank.T).max(1)
                    score, patches = model.predict(frame)
                    torch.testing.assert_close(patches, 1 - nearest_score.clamp(-1, 1))
                    self.assertAlmostEqual(score, patches.topk(2).values.mean().item())
                    select = torch.argsort(patches, stable=True)[:-2]
                    h_hist.append(fixed_design[nearest[select]].double())
                    y_hist.append((frame[select] - self.p0[nearest[select]]).double())
                    weights = [w * gamma for w in weights] + [1 - gamma]
                    gram = sum(w * h.T @ h / len(h) for h, w in zip(h_hist, weights))
                    cross = sum(w * h.T @ y / len(h) for h, y, w in zip(h_hist, y_hist, weights))
                    reg = torch.diag(torch.tensor([0]+[model.ridge]*4, dtype=gram.dtype))
                    expected = torch.linalg.solve(gram + reg, cross).float()
                    model.update(frame)
                    torch.testing.assert_close(model.coef, expected, atol=2e-5, rtol=2e-5)
                    torch.testing.assert_close(model.unit_bank, F.normalize(self.p0 + fixed_design @ expected, dim=1))
                    self.assertTrue(torch.equal(model.p0, self.p0))
                    self.assertTrue(torch.equal(model.design, fixed_design))
                with self.assertRaises(RuntimeError):
                    model.update(self.f[0])

    def test_freeze_and_soft_weighted_moments(self):
        model = OursV2Affine(rank=4)
        model.init_from_p0(self.p0[None])
        model.predict(self.f[0])
        model.update(self.f[0])
        frozen = [state.clone() for state in (model.gram, model.cross, model.coef, model.unit_bank)]
        model.predict(self.f[1])
        model.update(self.f[1], alpha=0.)
        for before, after in zip(frozen, (model.gram, model.cross, model.coef, model.unit_bank)):
            self.assertTrue(torch.equal(before, after))

        frame = self.f[2]
        _, matched = (F.normalize(frame, dim=1) @ model.unit_bank.T).max(1)
        _, scores = model.predict(frame)
        q50, q95 = torch.quantile(scores.double(), torch.tensor([.5, .95], dtype=torch.float64))
        w = 1 / (1 + ((scores.double() - q95).clamp_min(0) / (q95 - q50).clamp_min(1e-6)).square())
        h = model.design[matched].double()
        residual = (frame - model.p0[matched]).double()
        fraction = .35 * (1 - model.gamma)
        gram = (h.T * w) @ h / w.sum()
        cross = (h.T * w) @ residual / w.sum()
        model.update(frame, alpha=.35, soft_tail=True)
        torch.testing.assert_close(model.gram, frozen[0].lerp(gram, fraction))
        torch.testing.assert_close(model.cross, frozen[1].lerp(cross, fraction))
