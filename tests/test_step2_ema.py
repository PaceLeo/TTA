import unittest

import torch
import torch.nn.functional as F

from cnsr_net_post.baselines import FeatureEMA
from cnsr_net_post.forward_alignment import OursV2Affine


class Step2Tests(unittest.TestCase):
    def test_admitted_prototypes_follow_group_means(self):
        rng = torch.Generator().manual_seed(791)
        p0 = torch.randn(2, 5, 6, generator=rng)
        frame = torch.randn(25, 6, generator=rng)
        for admit, alpha in ((.50,.05), (.85,.05), (.75,.10), (.85,.15), (.95,.20)):
            model = FeatureEMA(alpha=alpha, admit=admit, ordered_sum=True)
            model.init_from_p0(p0)
            bank = model.prototypes.clone()
            _, distances = model.predict(frame)
            chosen = distances.argsort(stable=True)[:int(admit * len(frame))]
            query = F.normalize(frame, dim=1)
            nearest = (query @ bank.T).argmax(1)
            for idx in nearest[chosen].unique():
                mask = nearest[chosen] == idx
                target = query[chosen[mask]].mean(0)
                bank[idx] = F.normalize((1-alpha)*bank[idx] + alpha*target, dim=0)
            model.update(frame)
            torch.testing.assert_close(model.prototypes, bank)

    def test_norm_diagnostics_reflect_post_update_coefficients(self):
        rng = torch.Generator().manual_seed(490)
        m = OursV2Affine(rank=4)
        m.init_from_p0(torch.randn(4, 15, 8, generator=rng))
        self.assertEqual(m.last_diagnostics, {"bias_norm_post":0., "basis_norm_post":0.})
        frame = torch.randn(20, 8, generator=rng)
        m.predict(frame)
        m.update(frame)
        self.assertAlmostEqual(m.last_diagnostics["bias_norm_post"]**2 + m.last_diagnostics["basis_norm_post"]**2,
                               m.coef.norm().item()**2, places=5)
