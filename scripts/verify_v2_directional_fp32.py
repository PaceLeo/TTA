"""Independent trajectory check of the literal FP32 spectral reconstruction at constant gate."""
import argparse

import torch

from run_v2_base_screen import DEFAULT_SEEDS, OursV2Affine, run
from cnsr_net_post.forward_alignment import directional_spectrum


class LiteralConstant(OursV2Affine):
    def _update_moments(self, frame_gram, frame_cross, step):
        chol, a, axes = directional_spectrum(self.gram.float(), frame_gram.float())
        v = chol @ axes
        g = (v * (1 - step + step * a)) @ v.T
        diff = torch.linalg.solve_triangular(chol, frame_cross.float() - self.cross.float(), upper=False)
        h = self.cross.float() + (v * step) @ (axes.T @ diff)
        return ((g + g.T) * .5).double(), h.double()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, required=True)
    run(p.parse_args().seed, ["A","B1","B2","C"], {"constant_literal_fp32":{}}, model_class=LiteralConstant)
