"""Causal streaming anomaly-detection baselines for patch features."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from .eval_stream import BaseStreamingAD
from .forward_alignment import OursV2Affine, OursV2Cluster


class Static(BaseStreamingAD):
    """Frozen nearest-neighbour matching against all P0 patch tokens."""

    def init_from_p0(self, p0_feats: torch.Tensor) -> None:
        self.prototypes = F.normalize(p0_feats.float().reshape(-1, p0_feats.shape[-1]), dim=1)

    def predict(self, f_t: torch.Tensor) -> tuple[float, torch.Tensor]:
        current = F.normalize(f_t.float(), dim=1)
        similarities = current @ self.prototypes.T
        patch_scores = 1.0 - similarities.clamp(-1.0, 1.0).amax(dim=1)
        return self.image_score(patch_scores), patch_scores

    def update(self, f_t: torch.Tensor) -> None:
        del f_t


class FramewiseIN(Static):
    """Static nearest-neighbour matching after per-image instance normalization."""

    @staticmethod
    def normalize_frame(features: torch.Tensor) -> torch.Tensor:
        features = features.float()
        mean = features.mean(dim=0, keepdim=True)
        std = features.std(dim=0, keepdim=True, unbiased=False)
        return F.normalize((features - mean) / (std + 1e-6), dim=1)

    def init_from_p0(self, p0_feats: torch.Tensor) -> None:
        normalized = torch.stack([self.normalize_frame(frame) for frame in p0_feats])
        self.prototypes = normalized.reshape(-1, normalized.shape[-1])

    def predict(self, f_t: torch.Tensor) -> tuple[float, torch.Tensor]:
        return super().predict(self.normalize_frame(f_t))


class CausalTPA(BaseStreamingAD):
    """Same-coordinate prototypes with count-weighted causal updates."""

    def init_from_p0(self, p0_feats: torch.Tensor) -> None:
        normalized = F.normalize(p0_feats.float(), dim=2)
        self.prototypes = F.normalize(normalized.mean(dim=0), dim=1)
        self.counts = torch.full(
            (self.prototypes.shape[0],),
            p0_feats.shape[0],
            dtype=torch.long,
            device=p0_feats.device,
        )
        self._last_distances: torch.Tensor | None = None

    def predict(self, f_t: torch.Tensor) -> tuple[float, torch.Tensor]:
        current = F.normalize(f_t.float(), dim=1)
        similarities = (current * self.prototypes).sum(dim=1).clamp(-1.0, 1.0)
        patch_scores = 1.0 - similarities
        self._last_distances = patch_scores
        return self.image_score(patch_scores), patch_scores

    def update(self, f_t: torch.Tensor) -> None:
        if self._last_distances is None:
            raise RuntimeError("CausalTPA.update must follow predict for the same frame")
        current = F.normalize(f_t.float(), dim=1)
        selected_count = current.shape[0] // 2
        indices = torch.argsort(self._last_distances, stable=True)[:selected_count]
        old_counts = self.counts[indices].float().unsqueeze(1)
        updated = (self.prototypes[indices] * old_counts + current[indices]) / (old_counts + 1.0)
        self.prototypes[indices] = F.normalize(updated, dim=1)
        self.counts[indices] += 1
        self._last_distances = None


class FeatureEMA(Static):
    """Nearest-neighbour prototypes updated with a constant-step EMA."""

    def __init__(self, alpha: float = 0.05, top_k: int = 10, admit: float = 0.5, ordered_sum: bool = False) -> None:
        super().__init__(top_k=top_k)
        if not 0 < admit <= 1:
            raise ValueError("admit must be in (0, 1]")
        self.ordered_sum = ordered_sum
        self.admit = admit
        self.alpha = alpha
        self._last_features: torch.Tensor | None = None
        self._last_distances: torch.Tensor | None = None
        self._last_indices: torch.Tensor | None = None

    def predict(self, f_t: torch.Tensor) -> tuple[float, torch.Tensor]:
        current = F.normalize(f_t.float(), dim=1)
        similarities = current @ self.prototypes.T
        best_similarity, nearest_indices = similarities.max(dim=1)
        patch_scores = 1.0 - best_similarity.clamp(-1.0, 1.0)
        self._last_features = current
        self._last_distances = patch_scores
        self._last_indices = nearest_indices
        return self.image_score(patch_scores), patch_scores

    def update(self, f_t: torch.Tensor) -> None:
        if self._last_distances is None or self._last_indices is None:
            raise RuntimeError("FeatureEMA.update must follow predict for the same frame")
        current = self._last_features
        if current is None:
            current = F.normalize(f_t.float(), dim=1)
        selected_count = int(current.shape[0] * self.admit)
        selected = torch.argsort(self._last_distances, stable=True)[:selected_count]
        matched_indices = self._last_indices[selected]
        matched_features = current[selected]
        unique_indices, inverse = torch.unique(matched_indices, sorted=True, return_inverse=True)
        counts = torch.bincount(inverse, minlength=unique_indices.numel())
        if self.ordered_sum:
            order = torch.argsort(inverse, stable=True)
            feature_sums = torch.segment_reduce(matched_features[order], "sum", lengths=counts)
        else:
            feature_sums = current.new_zeros((unique_indices.numel(), current.shape[1]))
            feature_sums.index_add_(0, inverse, matched_features)
        means = feature_sums / counts.unsqueeze(1)
        updated = (1.0 - self.alpha) * self.prototypes[unique_indices] + self.alpha * means
        self.prototypes[unique_indices] = F.normalize(updated, dim=1)
        self._last_features = None
        self._last_distances = None
        self._last_indices = None


class _SoftMatch(NamedTuple):
    reference: torch.Tensor
    cosine_distance: torch.Tensor
    top1: torch.Tensor
    dispersion: torch.Tensor
    indices: torch.Tensor
    alpha: torch.Tensor


class _PendingFrame(NamedTuple):
    compensated: torch.Tensor
    reference: torch.Tensor
    raw_scale: torch.Tensor
    confidence: torch.Tensor
    dispersion: torch.Tensor
    distortion: torch.Tensor


class OursV1(BaseStreamingAD):
    """Single-frame translation estimator with frozen raw and cosine P0 banks."""

    GRID_SIZE = 37
    CHANNELS = 768
    BLOCK_SIZES = (6, 6, 6, 6, 6, 7)
    TAIL_QUANTILE = 0.95
    NOISE_FRACTION = 0.05

    def __init__(
        self,
        top_k: int = 10,
        match_top_k: int = 5,
        temperature: float = 0.05,
        normalize_patch_score: bool = True,
        process_noise_beta: float = 0.25,
        gain_shrinkage: float = 0.5,
        minimum_weight_ratio: float | None = None,
    ) -> None:
        super().__init__(top_k)
        if not 1 <= match_top_k <= 3 * self.GRID_SIZE**2 or temperature <= 0:
            raise ValueError("invalid neighbour count or softmax temperature")
        if not 0 <= process_noise_beta <= 1 or not 0 <= gain_shrinkage <= 1:
            raise ValueError("process_noise_beta and gain_shrinkage must be in [0, 1]")
        if minimum_weight_ratio is not None and not 0 <= minimum_weight_ratio <= 1:
            raise ValueError("minimum_weight_ratio must be in [0, 1]")
        self.match_top_k = match_top_k
        self.temperature = temperature
        self.normalize_patch_score = normalize_patch_score
        self.process_noise_beta = process_noise_beta
        self.gain_shrinkage = gain_shrinkage
        self.minimum_weight_ratio = minimum_weight_ratio
        self._pending: _PendingFrame | None = None
        self.last_diagnostics: dict[str, float | int] = {}
        self.last_residuals: torch.Tensor | None = None
        self.last_innovation: torch.Tensor | None = None

    def _match(self, query: torch.Tensor, held_out: int | None = None) -> _SoftMatch:
        unit_query = F.normalize(query, dim=1)
        similarities = unit_query @ self.p0_normalized.T
        if held_out is not None:
            n = query.shape[0]
            similarities[:, held_out * n : (held_out + 1) * n] = -torch.inf
        top, indices = similarities.topk(self.match_top_k, dim=1)
        alpha = (top / self.temperature).softmax(dim=1)
        raw_reference = torch.bmm(alpha.unsqueeze(1), self.p0_raw[indices]).squeeze(1)
        unit_reference = F.normalize(raw_reference, dim=1)
        cosine_distance = 1 - (unit_query * unit_reference).sum(dim=1).clamp(-1, 1)
        distances = (self.p0_normalized[indices] - unit_reference.unsqueeze(1)).norm(dim=2)
        dispersion = (alpha * distances).sum(dim=1)
        return _SoftMatch(raw_reference, cosine_distance, top[:, 0].clamp(-1, 1), dispersion, indices, alpha)

    @staticmethod
    def _regularize(scales: torch.Tensor) -> torch.Tensor:
        return ((scales.square() + scales.median().square()) * 0.5).sqrt().clamp_min(1e-6)

    def _correspondence(self, top1: torch.Tensor, dispersion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Both excess spread and loss of cosine similarity must be present.
        spread_excess = (dispersion / self.loo_dispersion_mean.clamp_min(1e-6) - 1).clamp_min(0)
        similarity_loss = (self.loo_top1_mean - top1).clamp_min(0) / (1 - self.loo_top1_mean).clamp_min(1e-6)
        distortion = spread_excess * similarity_loss
        return (1 + distortion).reciprocal(), distortion.mean()

    @staticmethod
    def _outlyingness(residuals: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        center = residuals.T.contiguous().median(dim=1).values
        return (residuals - center).norm(dim=1) / scales

    def _patch_weights(self, z: torch.Tensor, confidence: torch.Tensor) -> torch.Tensor:
        cutoff = self.irls_cutoff * (z.median() / self.irls_median).clamp_min(1)
        return (1 - (z / cutoff).square()).clamp_min(0).square() * confidence

    def _observation(
        self, residuals: torch.Tensor, weights: torch.Tensor, confidence: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        block_weights = self.block_membership @ weights
        block_sums = self.block_membership @ (weights[:, None] * residuals)
        total = block_weights.sum().clamp_min(1e-12)
        summed = block_sums.sum(dim=0)
        mean = summed / total
        coherence = (summed.norm() / (weights @ residuals.norm(dim=1)).clamp_min(1e-12)).clamp(0, 1)
        # W_b * (block_mean - mean) is defined even for an empty block.
        deviations = (block_sums - block_weights[:, None] * mean) / total
        inverse_effective_blocks = (block_weights / total).square().sum()
        dof = 1 - inverse_effective_blocks
        variance = deviations.square().sum(dim=0) / dof.clamp_min(1e-7) / confidence.mean().clamp_min(1e-12)
        return mean, coherence, variance, dof

    @torch.no_grad()
    def init_from_p0(self, p0_feats: torch.Tensor) -> None:
        shape = (4, self.GRID_SIZE**2, self.CHANNELS)
        if tuple(p0_feats.shape) != shape:
            raise ValueError(f"OursV1 expects P0 with shape {shape}")
        self.p0_raw = p0_feats.detach().float().flatten(0, 1).clone()
        self.p0_normalized = F.normalize(self.p0_raw, dim=1)
        axis = torch.tensor(
            [i for i, size in enumerate(self.BLOCK_SIZES) for _ in range(size)], device=p0_feats.device
        )
        count = len(self.BLOCK_SIZES)
        block_ids = (axis[:, None] * count + axis).flatten()
        self.block_membership = F.one_hot(block_ids, count**2).T.contiguous().float()

        frames = self.p0_raw.view(shape)
        loo = [self._match(frame, held_out=i) for i, frame in enumerate(frames)]
        residuals = [frame - match.reference for frame, match in zip(frames, loo)]
        self.tau_raw = self._regularize(torch.cat([e.norm(dim=1) for e in residuals]))
        self.tau_cos = self._regularize(torch.cat([match.cosine_distance for match in loo]))
        self.loo_top1_mean = torch.cat([match.top1 for match in loo]).mean()
        self.loo_dispersion_mean = torch.cat([match.dispersion for match in loo]).mean()

        # Each held-out query owns one prototype scale, in original bank order.
        z = [self._outlyingness(e, tau) for e, tau in zip(residuals, self.tau_raw.view(4, -1))]
        all_z = torch.cat(z)
        self.irls_median = all_z.median().clamp_min(1e-6)
        self.irls_cutoff = torch.quantile(all_z, self.TAIL_QUANTILE).clamp_min(1e-6)
        coherences, distortions, variances, block_ratios, frame_ratios = [], [], [], [], []
        block_sizes = self.block_membership.sum(dim=1)
        for e, match, frame_z in zip(residuals, loo, z):
            confidence, distortion = self._correspondence(match.top1, match.dispersion)
            weights = self._patch_weights(frame_z, confidence)
            _, coherence, variance, _ = self._observation(e, weights, confidence)
            coherences.append(coherence)
            distortions.append(distortion)
            variances.append(variance)
            block_ratios.append((self.block_membership @ weights) / block_sizes)
            frame_ratios.append(weights.mean())

        self.coherence_baseline = torch.stack(coherences).mean()
        self.distortion_cutoff = torch.stack(distortions).max()
        self.weight_floor = torch.minimum(
            torch.quantile(torch.cat(block_ratios), 0.05), torch.stack(frame_ratios).min()
        )
        if self.minimum_weight_ratio is not None:
            self.weight_floor = self.weight_floor.new_tensor(self.minimum_weight_ratio)
        self.process_noise_floor = (self.NOISE_FRACTION * torch.stack(variances).mean(dim=0)).clamp_min(1e-12)
        self.theta = torch.zeros_like(self.process_noise_floor)
        self.variance = self.process_noise_floor.clone()
        self.process_noise = self.process_noise_floor.clone()
        self._pending = None
        self.last_diagnostics = {}
        self.last_residuals = self.last_innovation = None

    @torch.no_grad()
    def predict(self, f_t: torch.Tensor) -> tuple[float, torch.Tensor]:
        if tuple(f_t.shape) != (self.GRID_SIZE**2, self.CHANNELS):
            raise ValueError("Frame features must match the P0 grid and channel dimension")
        compensated = f_t.float() - self.theta
        match = self._match(compensated)
        confidence, distortion = self._correspondence(match.top1, match.dispersion)
        raw_scale = (match.alpha * self.tau_raw[match.indices]).sum(dim=1)
        self._pending = _PendingFrame(
            compensated, match.reference, raw_scale, confidence, match.dispersion.mean(), distortion
        )
        scores = match.cosine_distance
        if self.normalize_patch_score:
            scores = scores / (match.alpha * self.tau_cos[match.indices]).sum(dim=1)
        return self.image_score(scores), scores

    @torch.no_grad()
    def update(self, f_t: torch.Tensor) -> None:
        pending = self._pending
        if pending is None:
            raise RuntimeError("OursV1.update must follow predict for the same frame")
        self._pending = None
        residuals = pending.compensated - pending.reference
        weights = self._patch_weights(self._outlyingness(residuals, pending.raw_scale), pending.confidence)
        innovation, coherence, noise, dof = self._observation(residuals, weights, pending.confidence)
        ratio = weights.mean()
        abstain = (
            (ratio < self.weight_floor) | (ratio == 0) | (dof <= 0)
            | ((pending.distortion > self.distortion_cutoff) & (coherence <= self.coherence_baseline))
        )
        mean_gain = ratio.new_zeros(())
        if not abstain.item():
            gamma = ((coherence - self.coherence_baseline) / (1 - self.coherence_baseline).clamp_min(1e-7)).clamp(0, 1)
            excess = (innovation.square() - noise - self.variance).clamp_min(0)
            self.process_noise = torch.maximum(
                self.process_noise_floor,
                (1 - self.process_noise_beta) * self.process_noise + self.process_noise_beta * gamma * excess,
            )
            prior = self.variance + self.process_noise
            gain_diag = (prior / (prior + noise.clamp_min(1e-12))).clamp(max=1 - torch.finfo(prior.dtype).eps)
            mean_gain = gain_diag.mean()
            gain = torch.lerp(gain_diag, mean_gain.expand_as(gain_diag), self.gain_shrinkage)
            self.theta = self.theta + gain * innovation
            self.variance = (1 - gain) * prior

        # A read-only observer can take a spectrum of these pre-update innovations.
        self.last_residuals = residuals
        self.last_innovation = innovation
        probes = torch.stack((coherence, pending.dispersion, ratio, abstain, mean_gain,
                              self.theta.norm(), pending.distortion, noise.mean())).tolist()
        self.last_diagnostics = dict(zip(
            ("coherence", "corr_ambiguity", "eff_weight_ratio", "abstained", "mean_gain",
             "theta_norm", "corr_distortion", "mean_observation_variance"), probes
        ))
        self.last_diagnostics["abstained"] = int(probes[3])

    def calibration_summary(self) -> dict[str, float]:
        return {
            "m0": self.irls_median.item(),
            "c_cut": self.irls_cutoff.item(),
            "tail_width_ratio": (self.irls_cutoff / self.irls_median).item(),
            "loo_mean_top1": self.loo_top1_mean.item(),
            "loo_mean_dispersion": self.loo_dispersion_mean.item(),
            "c_base": self.coherence_baseline.item(),
            "distortion_cutoff": self.distortion_cutoff.item(),
            "effective_weight_floor": self.weight_floor.item(),
            "mean_q0": self.process_noise_floor.mean().item(),
        }


class OfflineOracle(Static):
    """Frozen nearest-neighbour baseline initialized from labelled stream normals."""

    def __init__(self, oracle_feats: torch.Tensor, top_k: int = 10) -> None:
        super().__init__(top_k=top_k)
        self.prototypes = F.normalize(oracle_feats.float().reshape(-1, oracle_feats.shape[-1]), dim=1)

    def init_from_p0(self, p0_feats: torch.Tensor) -> None:
        del p0_feats


BASELINE_CLASSES: dict[str, type[BaseStreamingAD]] = {
    "Static": Static,
    "FramewiseIN": FramewiseIN,
    "CausalTPA": CausalTPA,
    "FeatureEMA": FeatureEMA,
    "OursV1": OursV1,
    "OursV2-Affine": OursV2Affine,
    "OursV2-Cluster": OursV2Cluster,
}
