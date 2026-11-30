import csv
from pathlib import Path
import unittest

import torch

from cnsr_net_post.forward_alignment import directional_moments, directional_spectrum, pca_coordinates


class DirectionalTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(398)
        x = torch.randn(72, 12, generator=rng, dtype=torch.double)
        y = torch.randn(5, 12, generator=rng, dtype=torch.double)
        self.g = x.T @ x / len(x)
        self.dg = y.T @ y / len(y)
        self.theta = torch.randn(12, 32, generator=rng, dtype=torch.double)
        self.h, self.dh = self.g @ self.theta, self.dg @ self.theta

    def test_generalized_eigen_update_reduces_to_lerp(self):
        l, a, q = directional_spectrum(self.g, self.dg)
        v = l @ q
        raw_g = (v * (.95 + .05 * a)) @ v.T
        raw_h = self.h + .05 * v @ q.T @ torch.linalg.solve_triangular(l, self.dh-self.h, upper=False)
        g,h = directional_moments(self.g,self.h,self.dg,self.dh,.05,"constant")
        torch.testing.assert_close(g,raw_g,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(h,raw_h,atol=1e-12,rtol=1e-12)
        self.assertTrue(torch.equal(g,self.g.lerp(self.dg,.05)))
        self.assertTrue(torch.equal(h,self.h.lerp(self.dh,.05)))

    def test_unbiased_and_spd_for_rank_deficient_frame(self):
        for gate in ("linear","smooth"):
            for dg in (self.dg, torch.zeros_like(self.dg), self.dg*100):
                g,h = directional_moments(self.g,self.h,dg,dg@self.theta,.05,gate)
                self.assertEqual(torch.linalg.cholesky_ex(g)[1].item(),0)
                torch.testing.assert_close(h,g@self.theta,atol=3e-5,rtol=3e-5)

    def test_excitation_invariant_under_diagonal_rescaling(self):
        d = torch.diag(torch.logspace(-2,2,len(self.g),dtype=torch.double))
        a = directional_spectrum(self.g,self.dg)[1]
        scaled = directional_spectrum(d@self.g@d,d@self.dg@d)[1]
        torch.testing.assert_close(a,scaled,atol=1e-11,rtol=1e-11)

    def test_spectral_normalization(self):
        rng = torch.Generator().manual_seed(825)
        x = torch.randn(64,12,generator=rng) * torch.arange(1,13)
        for beta in (0.,.5,1.):
            coords,axes = pca_coordinates(x,8,beta)
            raw = (x-x.mean(0)) @ axes
            sig = raw.std(0,unbiased=False)
            expected = raw*sig.pow(beta-1)/sig.pow(2*beta).mean().sqrt()
            torch.testing.assert_close(coords,expected,atol=2e-5,rtol=2e-5)
            self.assertAlmostEqual(coords.var(0,unbiased=False).mean().item(),1.,places=5)

    def test_constant_gate_all_four_flow_journals(self):
        root = Path(__file__).resolve().parents[1]/"results"
        if not (root/"v2_base_screen/B1/constant").is_dir():
            self.skipTest("Four-flow experiment journals are required for the real-data regression")
        for flow in ("A","B1","B2","C"):
            measured = sorted((root/"v2_base_screen"/flow/"constant").glob("*.csv"))
            self.assertEqual(len(measured),15)
            for path in measured:
                history = root/"ours_v2/gamma_0.95"/f"stream_{flow}/logs"/("OursV2-Affine__"+path.name)
                with path.open() as a, history.open() as b:
                    pairs = list(zip(csv.DictReader(a), csv.DictReader(b), strict=True))
                self.assertEqual(len(pairs),1200)
                self.assertTrue(all(x["frame_id"]==y["frame_id"] and x["pred"]==y["pred"]
                                    for x,y in pairs))
                self.assertLess(max(abs(float(x["score"])-float(y["score"])) for x,y in pairs),1e-6)
