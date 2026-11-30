"""Forward transformations of a frozen first-item prototype bank."""

from abc import abstractmethod

import torch
import torch.nn.functional as F

from .eval_stream import BaseStreamingAD


def cluster_p0(units, k, seed):
    # Farthest-first initialization and spherical Lloyd iterations on P0 alone.
    centers = [units[seed % len(units)]]
    best = units @ centers[0]
    for _ in range(1, k):
        center = units[best.argmin()]
        centers.append(center)
        best = torch.maximum(best, units @ center)
    centers = torch.stack(centers)
    previous = None
    for _ in range(50):
        labels = (units @ centers.T).argmax(1)
        if previous is not None and torch.equal(labels, previous):
            break
        membership = F.one_hot(labels, k).to(units.dtype)
        sums = membership.T @ units
        centers = torch.where(membership.sum(0)[:, None] > 0, F.normalize(sums, dim=1), centers)
        previous = labels
    labels = (units @ centers.T).argmax(1)
    if labels.unique().numel() != k:
        raise ValueError(f"P0 has fewer than {k} populated clusters")
    return labels


def pca_coordinates(p0, rank, beta=0.):
    centered = p0.double() - p0.double().mean(0)
    cov = centered.T @ centered / len(centered)
    eigen, axes = torch.linalg.eigh(cov.cpu())
    axes = axes[:, -rank:].flip(1).to(p0.device)
    scale = eigen[-rank:].flip(0).to(p0.device).clamp_min(1e-12).sqrt()
    coordinates = (centered @ axes) / scale
    if beta != 0:
        weights = scale.pow(beta)
        coordinates *= weights / weights.square().mean().sqrt()
    return coordinates.float(), axes.float()


def cluster_coordinates(p0, seed, k):
    labels = cluster_p0(F.normalize(p0, dim=1), k, seed)
    memberships = F.one_hot(labels, k).float()
    frequency = memberships.mean(0)
    return (memberships - frequency) / frequency.sqrt()


def solve_forward_ridge(gram, cross, ridge, output_axes=None):
    n = gram[0, 0]
    mean_h, mean_y = gram[0, 1:] / n, cross[0] / n
    covariance = gram[1:, 1:] / n - torch.outer(mean_h, mean_h)
    covariance.diagonal().add_(ridge)
    slopes = torch.linalg.solve(covariance, cross[1:] / n - torch.outer(mean_h, mean_y))
    if output_axes is not None:
        axes = output_axes.double()
        slopes = (slopes @ axes) @ axes.T
    return torch.cat([(mean_y - mean_h @ slopes)[None], slopes]).float()


def directional_spectrum(gram, frame_gram):
    """Generalized excitation eigenvalues and eigenvectors in Cholesky coordinates."""
    chol, info = torch.linalg.cholesky_ex(gram)
    if info.item():
        chol = torch.linalg.cholesky(gram + 1e-6 * torch.eye(
            len(gram), device=gram.device, dtype=gram.dtype))
    left = torch.linalg.solve_triangular(chol, frame_gram, upper=False)
    relative = torch.linalg.solve_triangular(chol, left.T.contiguous(), upper=False)
    excitation, axes = torch.linalg.eigh((relative + relative.T) * .5)
    return chol, excitation.clamp_min(0), axes


def directional_moments(gram, cross, frame_gram, frame_cross, step, gate):
    if gate == "constant":
        # For eta_j = step both equations simplify exactly to historical V2.
        return gram.lerp(frame_gram, step), cross.lerp(frame_cross, step)
    chol, excitation, axes = directional_spectrum(gram.float(), frame_gram.float())
    if gate == "linear":
        eta = step * excitation.clamp_max(1)
    elif gate == "smooth":
        eta = step * excitation / (1 + excitation)
    else:
        raise ValueError(f"Unknown excitation gate {gate!r}")
    basis = chol @ axes
    next_gram = (basis * (1 + eta * (excitation - 1))) @ basis.T
    residual = torch.linalg.solve_triangular(chol, frame_cross.float() - cross.float(), upper=False)
    next_cross = cross.float() + (basis * eta) @ (axes.T @ residual)
    return ((next_gram + next_gram.T) * .5).double(), next_cross.double()


class ForwardRidgeAD(BaseStreamingAD):
    """Exponentially weighted forward registration of a frozen P0 bank."""

    def __init__(self, gamma=0.95, ridge=0.03, rank=32, seed=2026, top_k=10):
        super().__init__(top_k)
        if not 0 < gamma < 1 or ridge <= 0 or rank < 1:
            raise ValueError("Expected positive ridge and rank, and gamma in (0, 1)")
        self.gamma, self.ridge, self.rank, self.seed = gamma, ridge, rank, seed

    def _update_moments(self, gram, cross, step):
        return self.gram.lerp(gram, step), self.cross.lerp(cross, step)

    @abstractmethod
    def _coordinates(self, p0):
        pass

    @torch.no_grad()
    def init_from_p0(self, p0_feats):
        if p0_feats.ndim != 3 or min(p0_feats.shape) < 1:
            raise ValueError("Expected P0 as images by patches by channels")
        self.p0 = p0_feats.detach().flatten(0, 1).float().clone()
        self.design = F.pad(self._coordinates(self.p0), (1, 0), value=1.)
        self.gram = (self.design.T @ self.design).double() / len(self.p0)
        self.cross = self.p0.new_zeros((self.design.shape[1], self.p0.shape[1]), dtype=torch.float64)
        self.coef = torch.zeros_like(self.cross, dtype=torch.float32)
        self.unit_bank = F.normalize(self.p0, dim=1)
        self._pending = None

    @torch.no_grad()
    def predict(self, f_t):
        if f_t.ndim != 2 or f_t.shape[1] != self.p0.shape[1]:
            raise ValueError("Invalid patch feature shape")
        current = F.normalize(f_t.float(), dim=1)
        maxima, ids = (current @ self.unit_bank.T).max(dim=1)
        scores = 1 - maxima.clamp(-1, 1)
        self._pending = (ids, scores)
        return self.image_score(scores), scores

    @torch.no_grad()
    def update(self, f_t, *, alpha=1.0, soft_tail=False):
        if self._pending is None:
            raise RuntimeError("Forward registration update requires a prediction")
        ids, scores = self._pending
        self._pending = None
        if not 0 <= alpha <= 1:
            raise ValueError("Frame reliability must be in [0, 1]")
        if alpha == 0:
            return

        if soft_tail:
            q50, q95 = torch.quantile(scores, scores.new_tensor([.50, .95]))
            excess = (scores - q95).clamp_min(0) / (q95 - q50).clamp_min(1e-6)
            weights = (1 + excess.square()).reciprocal()
            h = self.design[ids]
            y = f_t.float() - self.p0[ids]
            weighted_h = h * (weights / weights.sum())[:, None]
            gram = (weighted_h.T @ h).double()
            cross = (weighted_h.T @ y).double()
        else:
            keep = len(ids) - min(self.top_k, len(ids)-1)
            selected = torch.argsort(scores, stable=True)[:keep]
            matched = ids[selected]
            h = self.design[matched]
            y = f_t[selected].float() - self.p0[matched]
            gram = (h.T @ h).double() / keep
            cross = (h.T @ y).double() / keep
        step = alpha * (1 - self.gamma)
        next_gram, next_cross = self._update_moments(gram, cross, step)
        coef = solve_forward_ridge(next_gram, next_cross, self.ridge)
        bank = F.normalize(self.p0 + self.design @ coef, dim=1)
        self.gram, self.cross, self.coef, self.unit_bank = next_gram, next_cross, coef, bank


class OursV2Affine(ForwardRidgeAD):
    @property
    def last_diagnostics(self):
        norms = torch.stack((self.coef[0].norm(), self.coef[1:].norm())).tolist()
        return dict(bias_norm_post=norms[0], basis_norm_post=norms[1])

    def __init__(self, *args, beta=0., direction="constant", **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = beta
        self.direction = direction

    def _update_moments(self, gram, cross, step):
        return directional_moments(self.gram, self.cross, gram, cross, step, self.direction)

    def _coordinates(self, p0):
        if self.rank > min(p0.shape):
            raise ValueError("PCA rank exceeds P0 dimensions")
        return pca_coordinates(p0, self.rank, self.beta)[0]


class OursV2Cluster(ForwardRidgeAD):
    def _coordinates(self, p0):
        return cluster_coordinates(p0, self.seed, self.rank)
