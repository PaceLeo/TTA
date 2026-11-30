import csv
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from cnsr_net_post.baselines import OursV1
from cnsr_net_post.eval_stream import StreamFrame, evaluate_stream, prediction_journal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_realiad_flows import B2ResidualSpectrum


class SmallGrid(OursV1):
    GRID_SIZE = 7
    BLOCK_SIZES = (2, 2, 3)
    CHANNELS = 4


class OursV1Tests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(38)
        self.p0 = torch.randn(4, 49, 4, generator=rng)
        self.query = torch.randn(49, 4, generator=rng)
        self.model = SmallGrid()
        self.model.init_from_p0(self.p0)

    def test_cross_image_scales_and_raw_soft_reference(self):
        model = self.model
        raw, cosine, centered_norms = [], [], []
        for i, frame in enumerate(self.p0):
            match = model._match(frame, held_out=i)
            self.assertTrue(torch.all(match.indices // 49 != i))
            reference = (match.alpha[:, :, None] * self.p0.flatten(0, 1)[match.indices]).sum(1)
            e = frame - reference
            raw.append(e.norm(dim=1))
            cosine.append(1 - F.cosine_similarity(frame, reference).clamp(-1, 1))
            centered_norms.append((e - e.median(dim=0).values).norm(dim=1))
            torch.testing.assert_close(match.reference, reference)
        raw, cosine = torch.cat(raw), torch.cat(cosine)
        scales = (0.5 * (raw.square() + raw.median().square())).sqrt()
        torch.testing.assert_close(model.tau_raw, scales)
        torch.testing.assert_close(model.tau_cos, (0.5 * (cosine.square() + cosine.median().square())).sqrt())
        z = torch.cat(centered_norms) / scales
        torch.testing.assert_close(model.irls_cutoff, torch.quantile(z, 0.95))
        torch.testing.assert_close(model.irls_median, z.median())
        score, patches = model.predict(self.query)
        match = model._match(self.query)
        expected = (1 - F.cosine_similarity(self.query, match.reference)) / (match.alpha * model.tau_cos[match.indices]).sum(1)
        torch.testing.assert_close(expected, patches)
        self.assertAlmostEqual(score, patches.topk(10).values.mean().item())
        model.normalize_patch_score = False
        torch.testing.assert_close(model.predict(self.query)[1], 1 - F.cosine_similarity(self.query, match.reference))

    def test_block_standard_error_and_confidence(self):
        model = self.model
        weights = torch.linspace(0, 1, 49)
        weights[:14] = 0
        confidence = torch.linspace(0.5, 1, 49)
        mean, coherence, variance, dof = model._observation(self.query, weights, confidence)
        expected_mean = (weights[:, None] * self.query).sum(0) / weights.sum()
        expected_variance = torch.zeros(4)
        total_squared = 0
        for rows in (slice(0, 2), slice(2, 4), slice(4, 7)):
            for cols in (slice(0, 2), slice(2, 4), slice(4, 7)):
                block = self.query.view(7, 7, 4)[rows, cols]
                w = weights.view(7, 7)[rows, cols]
                if w.sum() > 0:
                    block_mean = (block * w[:, :, None]).sum((0, 1)) / w.sum()
                    expected_variance += w.sum().square() * (block_mean - expected_mean).square()
                    total_squared += w.sum().square()
        b_eff = weights.sum().square() / total_squared
        expected_variance *= b_eff / (b_eff - 1) / weights.sum().square() / confidence.mean()
        torch.testing.assert_close(mean, expected_mean)
        torch.testing.assert_close(variance, expected_variance)
        torch.testing.assert_close(dof, 1 - 1 / b_eff)
        torch.testing.assert_close(coherence, expected_mean.norm() * weights.sum() / (weights @ self.query.norm(dim=1)))
        uniform, distortion = model._correspondence(torch.zeros(2), torch.zeros(2))
        torch.testing.assert_close(uniform, torch.ones(2))
        self.assertEqual(distortion.item(), 0)

    def test_same_frame_process_noise_and_abstention(self):
        m = self.model
        frozen_raw, frozen_unit = m.p0_raw.clone(), m.p0_normalized.clone()
        m.predict(self.query)
        m.predict(self.query + 1)
        self.assertTrue(torch.equal(m.theta, torch.zeros_like(m.theta)))
        torch.testing.assert_close(m.variance, m.process_noise_floor)
        torch.testing.assert_close(m.process_noise, m.process_noise_floor)
        m.coherence_baseline.zero_()
        m.weight_floor.zero_()
        shift = torch.tensor([2., -4., 3., 5.])
        e = self.query + shift
        e[0] += 100
        p = m._pending
        m._pending = p._replace(compensated=p.reference + e)
        w = m._patch_weights(m._outlyingness(e, p.raw_scale), p.confidence)
        self.assertEqual(w[0].item(), 0)
        torch.testing.assert_close(m._outlyingness(e, p.raw_scale), m._outlyingness(e - shift, p.raw_scale))
        innovation, c, r, _ = m._observation(e, w, p.confidence)
        q = torch.maximum(m.process_noise_floor, .75 * m.process_noise + .25 * c * (innovation.square() - r - m.variance).clamp_min(0))
        prior = m.variance + q
        diag = prior / (prior + r)
        gain = (diag + diag.mean()) / 2
        m.update(self.query + 1)
        torch.testing.assert_close(m.process_noise, q)
        torch.testing.assert_close(m.variance, prior * (1 - gain))
        torch.testing.assert_close(m.theta, gain * innovation)
        self.assertTrue(torch.equal(m.p0_raw, frozen_raw))
        self.assertTrue(torch.equal(m.p0_normalized, frozen_unit))
        before = [x.clone() for x in (m.theta, m.variance, m.process_noise)]
        m.predict(self.query)
        m.weight_floor.fill_(1)
        m.update(self.query)
        self.assertEqual(m.last_diagnostics["abstained"], 1)
        self.assertEqual(m.last_diagnostics["mean_gain"], 0)
        for a, b in zip(before, (m.theta, m.variance, m.process_noise)):
            self.assertTrue(torch.equal(a, b))
        with self.assertRaises(RuntimeError):
            m.update(self.query)

    def test_flat_p0_and_prediction_journal(self):
        p0 = torch.ones_like(self.p0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv"
            seen = []
            update = self.model.update

            def observe_update(features):
                with path.open() as source:
                    seen.append(len(list(csv.DictReader(source))))
                update(features)

            self.model.update = observe_update
            with prediction_journal(path) as record:
                evaluation = evaluate_stream(
                    self.model, p0, [p0[0], self.query],
                    [StreamFrame(0, 0, p0[0]), StreamFrame(1, 1, self.query)],
                    torch.device("cpu"), record_prediction=record,
                )
        self.assertEqual(seen, [1, 2])
        self.assertTrue(all(torch.isfinite(torch.tensor(list(row.values()))).all() for row in evaluation.frame_rows))
        self.assertTrue((self.model.process_noise_floor > 0).all())

    def test_b2_spectrum_matches_stacked_svd_and_excludes_other_frames(self):
        observer = B2ResidualSpectrum()
        patch_rows, frame_rows = [], []
        for i, label in ((399, 0), (400, 1), (401, 0), (799, 0), (800, 0)):
            frame = StreamFrame(i, label, self.query + i / 100)
            self.model.predict(frame.features)
            self.model.update(frame.features)
            observer.collect(frame, self.model)
            if 400 <= i < 800 and label == 0:
                patch_rows.append(self.model.last_residuals)
                frame_rows.append(self.model.last_innovation)
        with tempfile.TemporaryDirectory() as folder:
            import numpy as np
            path = Path(folder) / "spectrum.npz"
            rows = observer.save(path)
            with np.load(path) as saved:
                np.testing.assert_allclose(saved["patch"], torch.linalg.svdvals(torch.cat(patch_rows).double()), rtol=1e-5)
                np.testing.assert_allclose(saved["frame"], torch.linalg.svdvals(torch.stack(frame_rows).double()))
        self.assertEqual([row["matrix_rows"] for row in rows], [98, 2])
