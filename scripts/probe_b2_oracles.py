"""Offline B2 alignment oracles. Fit each run and each 400-frame segment independently."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eval_realiad_flows import (
    DEFAULT_CATEGORIES, DEFAULT_FEATURE_ROOTS, DEFAULT_FLOW_ROOTS, DEFAULT_REFERENCE_ROOT,
    DEFAULT_SEEDS, PROJECT_ROOT, ReferenceFeatureStore, StreamFeatureStore, _physical_gpu_index, _read_csv,
)
from cnsr_net_post.forward_alignment import cluster_p0


OUTPUT = PROJECT_ROOT / "results/b2_oracle_probe"
CLUSTERS = (16, 32, 64)
METHODS = ("MeanShift", "GlobalShift", "CORAL", "MatchedAffine32", "Cluster16", "Cluster32", "Cluster64")
RIDGE = 1e-3
GLOBAL_STEPS = 20
CLUSTER_STEPS = 30
STOP_RTOL = 1e-3
CHUNK = 4


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.partial")
    with tmp.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def item_folds(rows, category, seed):
    # A single physical S-number is always on the same side, including repeated images or other views.
    ids = {r["sample_id"] for r in rows}
    if "" in ids:
        raise ValueError("Missing physical item ID")
    ordered = sorted(ids, key=lambda s: hashlib.sha256(f"B2-oracle|{category}|{seed}|{s}".encode()).digest())
    by_id = {s: i % 2 for i, s in enumerate(ordered)}
    return np.array([by_id[r["sample_id"]] for r in rows])




def moments(frames, indices):
    d = frames.shape[-1]
    total = frames.new_zeros(d, dtype=torch.float64)
    gram = frames.new_zeros((d, d), dtype=torch.float64)
    for ix in indices.split(CHUNK):
        x = frames[ix].reshape(-1, d)
        total += x.sum(0, dtype=torch.float64)
        gram += x.T @ x
    n = len(indices) * frames.shape[1]
    mean = total / n
    cov = (gram - n * torch.outer(mean, mean)) / (n - 1)
    return mean, cov


def covariance_root(cov, inverse):
    eigen, vectors = torch.linalg.eigh(cov.cpu())
    regularized = eigen.clamp_min(0) + (RIDGE * cov.diag().mean().item())
    powers = regularized.clamp_min(1e-12).pow(-0.5 if inverse else 0.5)
    return ((vectors * powers) @ vectors.T).to(cov.device)


class SegmentProbe:
    def __init__(self, frames, p0, labels):
        self.frames = frames
        self.p0 = p0
        self.units = F.normalize(p0, dim=1)
        self.labels = labels
        self.global_labels = torch.zeros(len(p0), device=p0.device, dtype=torch.long)
        self.dots = frames @ self.units.T
        self.norm2 = frames.square().sum(dim=2)
        self.pmean = p0.double().mean(0)
        centered = p0.double() - self.pmean
        self.p_root = covariance_root(centered.T @ centered / (len(p0) - 1), inverse=False)

    def match(self, ix, theta, groups, offset):
        n, d = self.frames.shape[1:]
        x = self.frames[ix].reshape(-1, d)
        # Each candidate m is scored by cos(x - theta[group[m]], P0[m]).
        # Advanced indexing creates a private scratch buffer; the raw dots stay frozen.
        logits = self.dots[ix].reshape(-1, len(self.p0))
        logits.sub_(offset)
        if len(theta) == 1:
            values, nearest = logits.max(1)
            values = values / (x - theta).norm(dim=1).clamp_min(1e-12)
        else:
            norm2 = self.norm2[ix].reshape(-1, 1) - 2 * (x @ theta.T) + theta.square().sum(1)
            logits.mul_(norm2.clamp_min(1e-12).rsqrt()[:, groups])
            values, nearest = logits.max(1)
        return x, nearest, values.view(-1, n).clamp(-1, 1)

    def shift_stats(self, indices, theta, groups, cross=False):
        k, d = theta.shape
        sums = theta.new_zeros((k, d), dtype=torch.float64)
        counts = theta.new_zeros(k, dtype=torch.float64)
        xe = theta.new_zeros((d, d), dtype=torch.float64) if cross else None
        offset = (theta[groups] * self.units).sum(1)
        for ix in indices.split(CHUNK):
            x, nearest, _ = self.match(ix, theta, groups, offset)
            residual = x - self.p0[nearest]
            if k == 1:
                sums[0] += residual.sum(0, dtype=torch.float64)
                counts[0] += len(x)
            else:
                membership = F.one_hot(groups[nearest], k).to(x.dtype)
                sums += membership.T @ residual
                counts += membership.sum(0)
            if cross:
                xe += x.T @ residual
        means = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1), theta)
        return means.float(), counts, xe

    def fit_shift(self, indices, initial, groups, iterations, rtol):
        theta = initial
        for iteration in range(1, iterations + 1):
            next_theta, counts, _ = self.shift_stats(indices, theta, groups)
            change = ((next_theta - theta).norm() / next_theta.norm().clamp_min(1e-12)).item()
            theta = next_theta
            if change < rtol:
                break
        return theta, counts, change, iteration

    def shift_scores(self, indices, theta, groups):
        offset = (theta[groups] * self.units).sum(1)
        scores = []
        for ix in indices.split(CHUNK):
            _, _, similarities = self.match(ix, theta, groups, offset)
            scores.append((1 - similarities).topk(10, dim=1).values.mean(1))
        return torch.cat(scores).cpu().numpy()

    def affine_scores(self, indices, input_mean, output_mean, transform):
        scores = []
        for ix in indices.split(CHUNK):
            aligned = (self.frames[ix] - input_mean) @ transform + output_mean
            sim = F.normalize(aligned, dim=2) @ self.units.T
            distances = 1 - sim.amax(2).clamp(-1, 1)
            scores.append(distances.topk(10, dim=1).values.mean(1))
        return torch.cat(scores).cpu().numpy()

    def evaluate(self, fit, test, global_steps, cluster_steps, rtol):
        d = self.p0.shape[-1]
        mu, cov = moments(self.frames, fit)
        white = covariance_root(cov, inverse=True)
        theta_mean = (mu - self.pmean).float().view(1, d)
        zeros = torch.zeros_like(theta_mean)
        theta, _, change, passes = self.fit_shift(fit, zeros, self.global_labels, global_steps, rtol)
        output = {
            "MeanShift": self.shift_scores(test, theta_mean, self.global_labels),
            "GlobalShift": self.shift_scores(test, theta, self.global_labels),
            "CORAL": self.affine_scores(test, mu.float(), self.pmean.float(), (white @ self.p_root).float()),
        }
        diagnostics = {"global_final_relative_step": change, "global_passes": passes,
                       "global_theta_norm": theta.norm().item(), "global_max_passes": global_steps,
                       "cluster_max_passes": cluster_steps, "relative_tolerance": rtol}

        # Fit a rank-32 correction to x - matched_P0 using centered ridge regression.
        residual_mean, count, xe = self.shift_stats(fit, theta, self.global_labels, cross=True)
        cross_cov = (xe - count * torch.outer(mu, residual_mean[0].double())) / (count - 1)
        u, singular, vh = torch.linalg.svd((white @ cross_cov).cpu(), full_matrices=False)
        rank = min(32, d)
        low_rank = ((u[:, :rank] * singular[:rank]) @ vh[:rank]).to(mu.device)
        transform = torch.eye(d, device=mu.device, dtype=mu.dtype) - white @ low_rank
        output["MatchedAffine32"] = self.affine_scores(test, mu.float(), mu.float() - residual_mean[0], transform.float())
        for k, groups in self.labels.items():
            shifts, counts, change, passes = self.fit_shift(fit, theta.expand(k, d).contiguous(), groups, cluster_steps, rtol)
            output[f"Cluster{k}"] = self.shift_scores(test, shifts, groups)
            diagnostics[f"k{k}_empty_final"] = int((counts == 0).sum())
            diagnostics[f"k{k}_min_patch_count"] = int(counts.min().item())
            diagnostics[f"k{k}_final_relative_step"] = change
            diagnostics[f"k{k}_passes"] = passes
        return output, diagnostics


def run_segment(rows, folds, store, p0, clusters, global_steps, cluster_steps, rtol):
    device = p0.device
    frames = p0.new_empty((len(rows), 1369, 768))
    for i, row in enumerate(rows):
        frames[i].copy_(store.get(row, device))
    probe = SegmentProbe(frames, p0, clusters)
    clean = np.array([int(row["label"]) == 0 for row in rows])
    if len(rows) != 400 or clean.sum() != 380:
        raise ValueError("B2 segment composition changed")
    def indices(mask):
        return torch.as_tensor(np.flatnonzero(mask), device=device)

    predictions = {p: {m: np.full(len(rows), np.nan) for m in METHODS} for p in ("all_normal_fit", "item_oof")}
    metadata = []
    all_ids = indices(np.ones(len(rows), dtype=bool))
    static = probe.shift_scores(all_ids, p0.new_zeros((1, 768)), probe.global_labels)
    for heldout in (None, 0, 1):
        test = np.ones(len(rows), dtype=bool) if heldout is None else folds == heldout
        fit = clean if heldout is None else clean & ~test
        protocol = "all_normal_fit" if heldout is None else "item_oof"
        fit_ids = {r["sample_id"] for use, r in zip(fit, rows) if use}
        if heldout is not None and fit_ids & {r["sample_id"] for use, r in zip(test, rows) if use}:
            raise ValueError("Physical item in both fit and test")
        scores, diagnostics = probe.evaluate(indices(fit), indices(test), global_steps, cluster_steps, rtol)
        for name, values in scores.items():
            predictions[protocol][name][test] = values
        metadata.append({
            "protocol": protocol, "heldout_fold": "all" if heldout is None else heldout,
            "fit_normal_frames": int(fit.sum()), "fit_physical_ids": len(fit_ids),
            "fit_unique_sources": len({r["source_image_path"] for use, r in zip(fit, rows) if use}),
            "scored_frames": int(test.sum()), **diagnostics,
        })
    output = []
    for i, row in enumerate(rows):
        record = {k: row[k] for k in ("frame_index", "label", "view", "sample_id", "source_image_path")}
        record.update(item_fold=int(folds[i]), static_check=float(static[i]))
        for protocol, methods in predictions.items():
            for name, scores in methods.items():
                if not np.isfinite(scores[i]):
                    raise ValueError("Missing or non-finite oracle score")
                record[f"{protocol}_{name}"] = scores[i].item()
        output.append(record)
    return output, metadata


def load_b2_inputs():
    stream_root, feature_root = DEFAULT_FLOW_ROOTS["B2"], DEFAULT_FEATURE_ROOTS["B2"]
    feature_spec, ref_spec = [json.loads((p / "manifest.json").read_text()) for p in (feature_root, DEFAULT_REFERENCE_ROOT)]
    for k in ("checkpoint_sha256", "feature_shape_per_image", "model_name"):
        if feature_spec[k] != ref_spec[k]:
            raise ValueError(f"Reference/stream cache mismatch for {k}")
    streams = defaultdict(list)
    by_frame = {(r["category"], r["seed"], r["frame_index"]): r
                for r in _read_csv(feature_root / "sequence_feature_index.csv")}
    for row in _read_csv(stream_root / "sequences.csv"):
        index = by_frame[row["category"], row["seed"], row["frame_index"]]
        if (row["label"], row["image_path"]) != (index["label"], index["image_path"]):
            raise ValueError("Cache index and B2 sequence disagree")
        streams[row["category"], int(row["seed"])].append({**row, **index})
    refs = _read_csv(stream_root / "prototype_reference.csv")
    store, ref_store = StreamFeatureStore(feature_root), ReferenceFeatureStore(DEFAULT_REFERENCE_ROOT)
    return streams, refs, store, ref_store


@torch.inference_mode()
def run(args):
    _physical_gpu_index(args.device, None)
    device = torch.device(args.device)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    streams, refs, store, ref_store = load_b2_inputs()
    for category in args.categories:
        for seed in args.seeds:
            rows = sorted(streams[category, seed], key=lambda r: int(r["frame_index"]))
            if [int(r["frame_index"]) for r in rows] != list(range(1200)):
                raise ValueError("Incomplete B2 sequence")
            proto = [r for r in refs if r["category"] == category and int(r["seed"]) == seed]
            if len(proto) != 4 or any(r["reference_role"] != "prototype" for r in proto):
                raise ValueError("Expected four P0 references")
            p0 = torch.cat([ref_store.get(r, device) for r in proto])
            clusters = {k: cluster_p0(F.normalize(p0, dim=1), k, seed) for k in CLUSTERS}
            folds = item_folds(rows, category, seed)
            for seg in range(3):
                stem = f"{category}__seed{seed}__s{seg}"
                score_file = args.output / "scores" / f"{stem}.csv"
                fit_file = args.output / "fits" / f"{stem}.csv"
                if args.resume and score_file.exists() and fit_file.exists():
                    saved = _read_csv(fit_file)[0]
                    if (int(saved["global_max_passes"]), int(saved["cluster_max_passes"]), float(saved["relative_tolerance"])) != (
                        args.global_steps, args.cluster_steps, args.rtol
                    ):
                        raise ValueError("Cannot resume a run with different optimization settings")
                    continue
                interval = slice(seg * 400, (seg + 1) * 400)
                scores, fits = run_segment(rows[interval], folds[interval], store, p0, clusters,
                                           args.global_steps, args.cluster_steps, args.rtol)
                save_csv(fit_file, fits)
                save_csv(score_file, scores)
                print(f"{category} seed={seed} segment={seg} done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="+", choices=DEFAULT_CATEGORIES, default=DEFAULT_CATEGORIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--global-steps", type=int, default=GLOBAL_STEPS)
    parser.add_argument("--cluster-steps", type=int, default=CLUSTER_STEPS)
    parser.add_argument("--rtol", type=float, default=STOP_RTOL)
    args = parser.parse_args()
    if min(args.global_steps, args.cluster_steps) < 1 or args.rtol < 0:
        parser.error("step limits must be positive and relative tolerance non-negative")
    run(args)
