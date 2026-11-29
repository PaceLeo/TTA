"""Causal streaming anomaly-detection baselines for patch features."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .eval_stream import BaseStreamingAD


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

    def __init__(self, alpha: float = 0.05, top_k: int = 10) -> None:
        super().__init__(top_k=top_k)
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
        selected_count = current.shape[0] // 2
        selected = torch.argsort(self._last_distances, stable=True)[:selected_count]
        matched_indices = self._last_indices[selected]
        matched_features = current[selected]
        unique_indices, inverse = torch.unique(matched_indices, sorted=True, return_inverse=True)
        feature_sums = torch.zeros(
            (unique_indices.numel(), current.shape[1]),
            dtype=current.dtype,
            device=current.device,
        )
        feature_sums.index_add_(0, inverse, matched_features)
        counts = torch.bincount(inverse, minlength=unique_indices.numel()).to(current.dtype)
        means = feature_sums / counts.unsqueeze(1)
        updated = (1.0 - self.alpha) * self.prototypes[unique_indices] + self.alpha * means
        self.prototypes[unique_indices] = F.normalize(updated, dim=1)
        self._last_features = None
        self._last_distances = None
        self._last_indices = None


class OursV1(BaseStreamingAD):
    """Causal global-translation filter with frozen soft nearest-neighbour P0."""

    GRID_SIZE = 37
    BLOCK_SIZES = (6, 6, 6, 6, 6, 7)

    def __init__(
        self,
        top_k: int = 10,
        match_top_k: int = 5,
        temperature: float = 0.05,
        normalize_patch_score: bool = True,
        process_noise_beta: float = 0.25,
        gain_shrinkage: float = 0.5,
        minimum_weight_ratio: float = 0.10,
    ) -> None:
        super().__init__(top_k=top_k)
        if match_top_k < 1:
            raise ValueError("match_top_k must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 <= process_noise_beta <= 1:
            raise ValueError("process_noise_beta must be in [0, 1]")
        if not 0 <= gain_shrinkage <= 1:
            raise ValueError("gain_shrinkage must be in [0, 1]")
        if not 0 <= minimum_weight_ratio <= 1:
            raise ValueError("minimum_weight_ratio must be in [0, 1]")
        self.match_top_k = match_top_k
        self.temperature = temperature
        self.normalize_patch_score = normalize_patch_score
        self.process_noise_beta = process_noise_beta
        self.gain_shrinkage = gain_shrinkage
        self.minimum_weight_ratio = minimum_weight_ratio
        self._pending: dict[str, torch.Tensor] | None = None
        self.last_diagnostics: dict[str, float | int] = {}
        self.last_residuals: torch.Tensor | None = None

    def _match(
        self,
        query_normalized: torch.Tensor,
        candidates_raw: torch.Tensor,
        candidates_normalized: torch.Tensor,
        candidate_tau_raw: torch.Tensor | None = None,
        candidate_tau_cos: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        similarities = query_normalized @ candidates_normalized.T
        top_similarity, indices = similarities.topk(self.match_top_k, dim=1, sorted=True)
        weights = (top_similarity / self.temperature).softmax(dim=1)
        selected_raw = candidates_raw[indices]
        selected_normalized = candidates_normalized[indices]
        reference_raw = (weights.unsqueeze(-1) * selected_raw).sum(dim=1)
        reference_normalized = F.normalize(
            (weights.unsqueeze(-1) * selected_normalized).sum(dim=1), dim=1, eps=1e-8
        )
        dispersion = (
            weights
            * (selected_normalized - reference_normalized.unsqueeze(1)).square().sum(dim=2)
        ).sum(dim=1).clamp_min(0).sqrt()
        output = {
            "indices": indices,
            "weights": weights,
            "reference_raw": reference_raw,
            "reference_normalized": reference_normalized,
            "dispersion": dispersion,
            "top1": top_similarity[:, 0].clamp(-1.0, 1.0),
        }
        if candidate_tau_raw is not None and candidate_tau_cos is not None:
            output["tau_raw"] = (weights * candidate_tau_raw[indices]).sum(dim=1)
            output["tau_cos"] = (weights * candidate_tau_cos[indices]).sum(dim=1)
        return output

    @staticmethod
    def _coherence(residuals: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        selected = weights.unsqueeze(1) * residuals
        numerator = selected.sum(dim=0).norm()
        denominator = (weights * residuals.norm(dim=1)).sum()
        return numerator / denominator.clamp_min(1e-12)

    @classmethod
    def _block_means(
        cls, residuals: torch.Tensor, weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grid_weights = weights.reshape(cls.GRID_SIZE, cls.GRID_SIZE)
        grid_residuals = residuals.reshape(cls.GRID_SIZE, cls.GRID_SIZE, -1)
        block_weights: list[torch.Tensor] = []
        block_means: list[torch.Tensor] = []
        row_start = 0
        for height in cls.BLOCK_SIZES:
            column_start = 0
            for width in cls.BLOCK_SIZES:
                block_weight_map = grid_weights[
                    row_start : row_start + height, column_start : column_start + width
                ]
                block_residual = grid_residuals[
                    row_start : row_start + height, column_start : column_start + width
                ]
                block_weight = block_weight_map.sum()
                weighted_sum = (block_residual * block_weight_map.unsqueeze(-1)).sum(dim=(0, 1))
                block_weights.append(block_weight)
                block_means.append(weighted_sum / block_weight.clamp_min(1e-12))
                column_start += width
            row_start += height
        return torch.stack(block_weights), torch.stack(block_means)

    @staticmethod
    def _block_observation_variance(
        block_weights: torch.Tensor,
        block_means: torch.Tensor,
        mean_residual: torch.Tensor,
        mean_confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total_weight = block_weights.sum()
        squared_weight_sum = block_weights.square().sum()
        effective_blocks = total_weight.square() / squared_weight_sum.clamp_min(1e-12)
        variance = (
            block_weights.square().unsqueeze(1)
            * (block_means - mean_residual.unsqueeze(0)).square()
        ).sum(dim=0) / total_weight.square().clamp_min(1e-12)
        correction = effective_blocks / (effective_blocks - 1.0).clamp_min(1.0)
        variance = variance * correction / mean_confidence.clamp_min(1e-3)
        return variance, effective_blocks

    def _fit_local_scales(self) -> None:
        held_out_residuals: list[torch.Tensor] = []
        held_out_top1: list[torch.Tensor] = []
        held_out_dispersion: list[torch.Tensor] = []
        held_out_tau_raw: list[torch.Tensor] = []
        held_out_tau_cos: list[torch.Tensor] = []

        for held_out in range(self.p0_raw.shape[0]):
            query = self.p0_raw[held_out]
            remaining_mask = torch.arange(self.p0_raw.shape[0], device=query.device) != held_out
            candidates = self.p0_raw[remaining_mask].reshape(-1, self.p0_raw.shape[-1])
            matched = self._match(
                F.normalize(query, dim=1, eps=1e-8),
                candidates,
                F.normalize(candidates, dim=1, eps=1e-8),
            )
            residuals = query - matched["reference_raw"]
            cosine_distance = 1.0 - (
                F.normalize(query, dim=1, eps=1e-8) * matched["reference_normalized"]
            ).sum(dim=1).clamp(-1.0, 1.0)
            held_out_residuals.append(residuals)
            held_out_top1.append(matched["top1"])
            held_out_dispersion.append(matched["dispersion"])
            held_out_tau_raw.append(residuals.norm(dim=1))
            held_out_tau_cos.append(cosine_distance.clamp_min(0.0))

        all_tau_raw = torch.cat(held_out_tau_raw)
        all_tau_cos = torch.cat(held_out_tau_cos)
        median_raw = all_tau_raw.median().clamp_min(1e-6)
        median_cos = all_tau_cos.median().clamp_min(1e-6)
        self.tau_raw = (0.5 * all_tau_raw.square() + 0.5 * median_raw.square()).sqrt().clamp_min(1e-6)
        self.tau_cos = (0.5 * all_tau_cos.square() + 0.5 * median_cos.square()).sqrt().clamp_min(1e-6)
        self._loo_top1 = torch.cat(held_out_top1)
        self._loo_dispersion = torch.cat(held_out_dispersion)
        self.loo_top1_mean = self._loo_top1.mean().clamp_min(1e-6)
        self.loo_dispersion_q95 = torch.quantile(self._loo_dispersion, 0.95).clamp_min(1e-6)
        self._loo_dispersion_scale = self.loo_dispersion_q95

        normalized_residuals = []
        for residuals, scales in zip(held_out_residuals, held_out_tau_raw):
            centered = residuals - residuals.median(dim=0).values.unsqueeze(0)
            normalized_residuals.append(centered.norm(dim=1) / scales.clamp_min(1e-6))
        all_z = torch.cat(normalized_residuals)
        self.irls_median = all_z.median().clamp_min(1e-6)
        self.irls_cutoff = torch.quantile(all_z, 0.95).clamp_min(self.irls_median)

        calibration_coherence: list[torch.Tensor] = []
        calibration_block_variances: list[torch.Tensor] = []
        for residuals, scales, top1, dispersion in zip(
            held_out_residuals,
            torch.cat(held_out_tau_raw).split(self.p0_raw.shape[1]),
            self._loo_top1.split(self.p0_raw.shape[1]),
            self._loo_dispersion.split(self.p0_raw.shape[1]),
        ):
            centered = residuals - residuals.median(dim=0).values.unsqueeze(0)
            z = centered.norm(dim=1) / scales.clamp_min(1e-6)
            cutoff = self.irls_cutoff * torch.maximum(
                z.median() / self.irls_median, z.new_tensor(1.0)
            )
            irls = (1.0 - (z / cutoff.clamp_min(1e-6)).square()).square()
            irls = torch.where(z < cutoff, irls, torch.zeros_like(irls))
            corr = self._correspondence_confidence(top1, dispersion)
            combined = irls * corr
            calibration_coherence.append(self._coherence(residuals, combined))
            mean_residual = (residuals * combined.unsqueeze(1)).sum(dim=0) / combined.sum().clamp_min(1e-6)
            block_weights, block_means = self._block_means(residuals, combined)
            block_variance, _ = self._block_observation_variance(
                block_weights, block_means, mean_residual, corr.mean()
            )
            calibration_block_variances.append(block_variance)

        self.corr_ambiguity_baseline = float(self._loo_dispersion.mean().item())
        loo_frame_distortions = [
            self._frame_corr_distortion(top1, dispersion)
            for top1, dispersion in zip(
                self._loo_top1.split(self.p0_raw.shape[1]),
                self._loo_dispersion.split(self.p0_raw.shape[1]),
            )
        ]
        self.corr_distortion_cutoff = torch.quantile(
            torch.stack(loo_frame_distortions), 0.95
        ).clamp_min(0.0)
        self.coherence_baseline = torch.stack(calibration_coherence).mean().clamp(0.0, 0.999)
        base_block_variance = torch.stack(calibration_block_variances).mean(dim=0).clamp_min(1e-8)
        self.process_noise_floor = 0.05 * base_block_variance
        self.theta = torch.zeros_like(base_block_variance)
        self.variance = 0.05 * base_block_variance
        self.process_noise = self.process_noise_floor.clone()

    def _correspondence_confidence(
        self, top1: torch.Tensor, dispersion: torch.Tensor
    ) -> torch.Tensor:
        top1_confidence = (top1 / self.loo_top1_mean).clamp(0.05, 1.0)
        dispersion_confidence = (
            self._loo_dispersion_scale / dispersion.clamp_min(1e-6)
        ).clamp(max=1.0).clamp_min(0.05)
        return (top1_confidence * dispersion_confidence).clamp(1e-3, 1.0)

    def _frame_corr_distortion(
        self, top1: torch.Tensor, dispersion: torch.Tensor
    ) -> torch.Tensor:
        dispersion_excess = dispersion / self._loo_dispersion_scale
        similarity_drop = (self.loo_top1_mean - top1).clamp_min(0.0) / self.loo_top1_mean
        return (dispersion_excess + similarity_drop).mean()

    def init_from_p0(self, p0_feats: torch.Tensor) -> None:
        if p0_feats.ndim != 3 or tuple(p0_feats.shape[1:]) != (self.GRID_SIZE**2, 768):
            raise ValueError("OursV1 expects P0 features with shape (4, 1369, 768)")
        if p0_feats.shape[0] != 4:
            raise ValueError("OursV1 requires exactly four P0 reference images")
        self.p0_raw = p0_feats.float().detach().clone()
        self.p0_normalized = F.normalize(self.p0_raw.reshape(-1, 768), dim=1, eps=1e-8)
        self._fit_local_scales()
        self._pending = None
        self.last_diagnostics = {}
        self.last_residuals = None

    def predict(self, f_t: torch.Tensor) -> tuple[float, torch.Tensor]:
        if f_t.ndim != 2 or tuple(f_t.shape) != (self.GRID_SIZE**2, 768):
            raise ValueError("OursV1 expects frame features with shape (1369, 768)")
        compensated = f_t.float() - self.theta.unsqueeze(0)
        matched = self._match(
            F.normalize(compensated, dim=1, eps=1e-8),
            self.p0_raw.reshape(-1, 768),
            self.p0_normalized,
            self.tau_raw,
            self.tau_cos,
        )
        residuals = compensated - matched["reference_raw"]
        normalized_compensated = F.normalize(compensated, dim=1, eps=1e-8)
        cosine_distance = 1.0 - (
            normalized_compensated * matched["reference_normalized"]
        ).sum(dim=1).clamp(-1.0, 1.0)
        patch_scores = cosine_distance.clamp_min(0.0)
        if self.normalize_patch_score:
            patch_scores = patch_scores / matched["tau_cos"].clamp_min(1e-6)
        self._pending = {
            "residuals": residuals,
            "tau_raw": matched["tau_raw"].clamp_min(1e-6),
            "top1": matched["top1"],
            "dispersion": matched["dispersion"],
        }
        return self.image_score(patch_scores), patch_scores

    def update(self, f_t: torch.Tensor) -> None:
        if self._pending is None:
            raise RuntimeError("OursV1.update must follow predict for the same frame")
        pending = self._pending
        self._pending = None
        residuals = pending["residuals"]
        self.last_residuals = residuals.detach()
        centered = residuals - residuals.median(dim=0).values.unsqueeze(0)
        z = centered.norm(dim=1) / pending["tau_raw"].clamp_min(1e-6)
        cutoff = self.irls_cutoff * torch.maximum(
            z.median() / self.irls_median, z.new_tensor(1.0)
        )
        irls = (1.0 - (z / cutoff.clamp_min(1e-6)).square()).square()
        irls = torch.where(z < cutoff, irls, torch.zeros_like(irls))
        confidence = self._correspondence_confidence(pending["top1"], pending["dispersion"])
        patch_weights = irls * confidence
        weight_ratio = patch_weights.mean()
        mean_confidence = (confidence * irls).sum() / irls.sum().clamp_min(1e-6)
        corr_distortion = self._frame_corr_distortion(pending["top1"], pending["dispersion"])
        mean_residual = (residuals * patch_weights.unsqueeze(1)).sum(dim=0) / patch_weights.sum().clamp_min(1e-6)
        coherence = self._coherence(residuals, patch_weights)
        block_weights, block_means = self._block_means(residuals, patch_weights)
        block_variance, effective_blocks = self._block_observation_variance(
            block_weights, block_means, mean_residual, mean_confidence
        )

        low_weight = bool((weight_ratio < self.minimum_weight_ratio).item())
        invalid_block_count = bool((effective_blocks <= 1.0).item())
        unseen_correspondence = bool(
            ((corr_distortion > self.corr_distortion_cutoff) & (coherence < self.coherence_baseline)).item()
        )
        abstained = low_weight or invalid_block_count or unseen_correspondence
        mean_gain = 0.0
        if not abstained:
            predicted_variance = self.variance + self.process_noise
            raw_gain = predicted_variance / (predicted_variance + block_variance).clamp_min(1e-8)
            mean_raw_gain = raw_gain.mean()
            gain = (1.0 - self.gain_shrinkage) * raw_gain + self.gain_shrinkage * mean_raw_gain
            mean_gain = float(gain.mean().item())
            consistency_gate = (
                (coherence - self.coherence_baseline)
                / (1.0 - self.coherence_baseline).clamp_min(1e-6)
            ).clamp(0.0, 1.0)
            excess_innovation = (
                mean_residual.square() - block_variance - self.variance
            ).clamp_min(0.0)
            self.process_noise = torch.maximum(
                self.process_noise_floor,
                (1.0 - self.process_noise_beta) * self.process_noise
                + self.process_noise_beta * consistency_gate * excess_innovation,
            )
            self.theta = self.theta + gain * mean_residual
            self.variance = ((1.0 - gain) * predicted_variance).clamp_min(1e-8)

        self.last_diagnostics = {
            "coherence": float(coherence.item()),
            "corr_ambiguity": float(pending["dispersion"].mean().item()),
            "eff_weight_ratio": float(weight_ratio.item()),
            "abstained": int(abstained),
            "mean_gain": mean_gain,
            "theta_norm": float(self.theta.norm().item()),
        }
        del f_t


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
}
