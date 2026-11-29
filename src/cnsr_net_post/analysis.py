"""Stage 1 analyses for class-wise false-positive disparity and global decomposition."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cnsr-net-post-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

Z_95 = 1.6448536269514722
Z_99 = 2.3263478740408408


def _cached_categories(cache_root: Path, dataset: str, split: str) -> set[str]:
    split_root = cache_root / dataset / split
    if not split_root.is_dir():
        raise FileNotFoundError(f"No {split} feature cache found: {split_root}")
    return {
        path.name for path in split_root.iterdir()
        if path.is_dir() and any(path.glob("part-*.pt"))
    }


def _load_category_shards(cache_root: Path, dataset: str, split: str, category: str) -> list[dict]:
    category_root = cache_root / dataset / split / category
    shards = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in sorted(category_root.glob("part-*.pt"))
    ]
    if not shards:
        raise FileNotFoundError(f"No cached shards for {dataset}/{split}/{category}: {category_root}")
    return shards


def _records_for_label(shards: list[dict], split: str, label: int) -> dict[str, np.ndarray]:
    global_features = []
    global_logits = []
    max_logits = []
    labels = []
    for shard in shards:
        keep = np.asarray(
            [row["split"] == split and int(row["label"]) == label for row in shard["records"]],
            dtype=bool,
        )
        if not keep.any():
            continue
        global_features.append(shard["global_features"].numpy()[keep])
        global_logits.append(shard["global_logits"].numpy()[keep])
        max_logits.append(shard["image_max_logits"].numpy()[keep])
        labels.extend([label] * int(keep.sum()))
    if not global_logits:
        return {
            "global_features": np.empty((0, 0), dtype=np.float32),
            "global_logits": np.empty(0, dtype=np.float32),
            "image_max_logits": np.empty(0, dtype=np.float32),
            "labels": np.empty(0, dtype=np.int64),
        }
    return {
        "global_features": np.concatenate(global_features),
        "global_logits": np.concatenate(global_logits),
        "image_max_logits": np.concatenate(max_logits),
        "labels": np.asarray(labels, dtype=np.int64),
    }


def _quantile_interval(values: np.ndarray, quantile: float, bootstrap: int, rng: np.random.Generator) -> tuple[float, float]:
    if values.size < 2 or bootstrap < 1:
        return float("nan"), float("nan")
    indices = rng.integers(0, values.size, size=(bootstrap, values.size))
    draws = np.quantile(values[indices], quantile, axis=1)
    return tuple(float(value) for value in np.quantile(draws, [0.025, 0.975]))


def _threshold_for_macro_fpr(scores_by_category: dict[str, np.ndarray], target: float = 0.05) -> tuple[float, float]:
    nonempty = [np.sort(values) for values in scores_by_category.values() if values.size]
    if not nonempty:
        raise ValueError("Cannot choose an FPR threshold without normal scores")
    candidates = np.unique(np.concatenate(nonempty))
    category_rates = np.stack(
        [1.0 - np.searchsorted(values, candidates, side="right") / values.size for values in nonempty]
    )
    macro_rates = category_rates.mean(axis=0)
    error = np.abs(macro_rates - target)
    best = np.flatnonzero(error == error.min())
    # On equally close operating points prefer the lower false-positive rate.
    selected = best[np.argmin(macro_rates[best])]
    return float(candidates[selected]), float(macro_rates[selected])


def _bootstrap_spearman(
    x: np.ndarray,
    y: np.ndarray,
    bootstrap: int,
    rng: np.random.Generator,
    score_groups: list[np.ndarray] | None = None,
    quantile: float | None = None,
) -> tuple[float, float, float]:
    observed = float(spearmanr(x, y).statistic)
    if bootstrap < 1 or x.size < 3:
        return observed, float("nan"), float("nan")
    values = []
    for _ in range(bootstrap):
        indices = rng.integers(0, x.size, size=x.size)
        sampled_y = y[indices]
        if score_groups is not None and quantile is not None:
            sampled_y = np.asarray(
                [
                    np.quantile(
                        group[
                            rng.integers(0, group.size, size=group.size)
                        ],
                        quantile,
                    )
                    for group in (score_groups[index] for index in indices)
                ],
                dtype=np.float64,
            )
        if np.unique(x[indices]).size < 2 or np.unique(sampled_y).size < 2:
            continue
        values.append(float(spearmanr(x[indices], sampled_y).statistic))
    low, high = np.quantile(values, [0.025, 0.975]) if values else (float("nan"), float("nan"))
    return observed, float(low), float(high)


def _loco_r2(features: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    predictions = np.full(targets.shape, np.nan, dtype=np.float64)
    for heldout in range(targets.size):
        train = np.arange(targets.size) != heldout
        mean = features[train].mean(axis=0)
        scale = features[train].std(axis=0)
        scale[scale < 1e-12] = 1.0
        normalized = (features[train] - mean) / scale
        design = np.column_stack([np.ones(normalized.shape[0]), normalized])
        coefficients, *_ = np.linalg.lstsq(design, targets[train], rcond=None)
        heldout_features = np.r_[1.0, (features[heldout] - mean) / scale]
        predictions[heldout] = heldout_features @ coefficients
    denominator = np.sum((targets - targets.mean()) ** 2)
    r2 = 1.0 - np.sum((targets - predictions) ** 2) / denominator if denominator > 0 else float("nan")
    return float(r2), predictions


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_prior(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"ImageNet prior not found: {path}. Run `cnsr-net-post imagenet-prior` first.")
    with np.load(path, allow_pickle=False) as data:
        mean = data["mean"].astype(np.float64)
        covariance = data["covariance"].astype(np.float64)
    return mean, covariance


def _validate_prior_checkpoint(prior_path: Path, cache_root: Path, datasets: list[str]) -> None:
    with np.load(prior_path, allow_pickle=False) as data:
        prior_backbone = str(data["backbone"].item())
        prior_weight_hash = str(data["weight_sha256"].item())
        prior_split = str(data["split"].item())
        prior_count = int(data["count"].item())
        is_smoke = bool(data["is_smoke"].item()) if "is_smoke" in data else False
        physical_gpu = int(data["physical_gpu"].item()) if "physical_gpu" in data else None
    if prior_split != "ImageNet validation":
        raise ValueError(f"Expected an ImageNet validation prior, found {prior_split!r}")
    if prior_count != 50000:
        raise ValueError(f"ImageNet validation prior must contain 50,000 images, found {prior_count}")
    if is_smoke:
        raise ValueError("A max-images ImageNet prior is a smoke-test artifact and cannot be used for Stage 1")
    if physical_gpu is None:
        raise ValueError("ImageNet prior is missing physical-GPU provenance")
    if physical_gpu == 1:
        raise ValueError("ImageNet prior was computed on excluded physical GPU 1")
    for dataset in datasets:
        run_path = cache_root / dataset / "run.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if run.get("is_smoke", False):
            raise ValueError(f"{dataset} feature cache is a limited smoke run, not a full dataset cache")
        model = run["model"]
        if model.get("physical_gpu") is None:
            raise ValueError(f"{dataset} cache is missing physical-GPU provenance")
        if int(model["physical_gpu"]) == 1:
            raise ValueError(f"{dataset} feature cache was computed on excluded physical GPU 1")
        if model["backbone"] != prior_backbone or model["weight_sha256"] != prior_weight_hash:
            raise ValueError(f"ImageNet prior checkpoint does not match the {dataset} feature cache")


def _plot_fpr(dataset: str, rows: list[dict], output_dir: Path) -> None:
    score_types = ["global", "maxpool"]
    categories = sorted({row["category"] for row in rows})
    figure, axis = plt.subplots(figsize=(max(8, len(categories) * 0.55), 4.8))
    positions = np.arange(len(categories))
    offsets = {"global": -0.14, "maxpool": 0.14}
    colors = {"global": "#315a7d", "maxpool": "#df7a35"}
    for score_type in score_types:
        values = [
            100 * next(
                row["heldout_fpr"] for row in rows
                if row["category"] == category and row["score_type"] == score_type
            )
            for category in categories
        ]
        axis.scatter(positions + offsets[score_type], values, label=score_type, color=colors[score_type], s=34)
    axis.axhspan(3, 8, color="#7eaa73", alpha=0.14, label="3–8% reference band")
    axis.axhline(5, color="#555555", linestyle="--", linewidth=1)
    axis.set_xticks(positions, categories, rotation=45, ha="right")
    axis.set_ylabel("Held-out normal FPR (%)")
    axis.set_title(f"{dataset}: leave-one-category-out FPR at 5% train macro-FPR")
    axis.legend(frameon=False, ncols=3)
    figure.tight_layout()
    figure.savefig(output_dir / f"{dataset}_loco_fpr.png", dpi=180)
    plt.close(figure)


def _plot_decomposition(dataset: str, rows: list[dict], output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(5.8, 5.0))
    x = np.asarray([row["prior_mean_logit"] for row in rows], dtype=float)
    y = np.asarray([row["observed_mean_logit"] for row in rows], dtype=float)
    axis.scatter(x, y, color="#315a7d", s=42)
    for row in rows:
        axis.annotate(row["category"], (row["prior_mean_logit"], row["observed_mean_logit"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    lower = min(float(x.min()), float(y.min()))
    upper = max(float(x.max()), float(y.max()))
    axis.plot([lower, upper], [lower, upper], color="#777777", linestyle="--", linewidth=1)
    axis.set_xlabel("Generic-prior contribution to mean logit")
    axis.set_ylabel("Observed mean normal logit")
    axis.set_title(f"{dataset}: exact global-logit mean decomposition")
    figure.tight_layout()
    figure.savefig(output_dir / f"{dataset}_mean_decomposition.png", dpi=180)
    plt.close(figure)


def _plot_q99(dataset: str, rows: list[dict], output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(5.8, 5.0))
    observed = np.asarray([row["q99_global"] for row in rows], dtype=float)
    predicted = np.asarray([row["gaussian_prior_q99"] for row in rows], dtype=float)
    axis.scatter(predicted, observed, color="#df7a35", s=42)
    for row in rows:
        axis.annotate(row["category"], (row["gaussian_prior_q99"], row["q99_global"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    lower = min(float(observed.min()), float(predicted.min()))
    upper = max(float(observed.max()), float(predicted.max()))
    axis.plot([lower, upper], [lower, upper], color="#777777", linestyle="--", linewidth=1)
    axis.set_xlabel("ImageNet Gaussian-prior q99 prediction")
    axis.set_ylabel("Observed training-normal q99")
    axis.set_title(f"{dataset}: global normal-logit tail")
    figure.tight_layout()
    figure.savefig(output_dir / f"{dataset}_q99_prior.png", dpi=180)
    plt.close(figure)


def _analyze_dataset(
    dataset: str,
    cache_root: Path,
    prior_mean: np.ndarray | None,
    prior_covariance: np.ndarray | None,
    output_dir: Path,
    bootstrap: int,
    seed: int,
    temperature: float,
) -> dict:
    categories = sorted(
        _cached_categories(cache_root, dataset, "train")
        & _cached_categories(cache_root, dataset, "test")
    )
    if len(categories) < 3:
        raise ValueError(f"{dataset} needs at least three cached categories for leave-one-category-out analysis")

    rng = np.random.default_rng(seed)
    per_category = []
    normal_global: dict[str, np.ndarray] = {}
    normal_maxpool: dict[str, np.ndarray] = {}
    for category in categories:
        train_shards = _load_category_shards(cache_root, dataset, "train", category)
        test_shards = _load_category_shards(cache_root, dataset, "test", category)
        train = _records_for_label(train_shards, "train", 0)
        test_normal = _records_for_label(test_shards, "test", 0)
        test_anomaly = _records_for_label(test_shards, "test", 1)
        del train_shards, test_shards
        if train["global_logits"].size < 2:
            continue
        normal_global[category] = train["global_logits"].astype(np.float64)
        normal_maxpool[category] = train["image_max_logits"].astype(np.float64)
        observed_mean = float(normal_global[category].mean())
        prior_mean_logit = None
        residual = None
        prior_sigma = None
        prior_q99 = None
        prior_q95 = None
        delta_text = None
        covariance_variance = None
        if prior_mean is not None and prior_covariance is not None:
            text_path = cache_root / dataset / "text_features" / f"{category}.pt"
            text = torch.load(text_path, map_location="cpu", weights_only=False)
            delta_text = text["delta_text"].numpy().astype(np.float64)
            if delta_text.shape[0] != prior_mean.shape[0]:
                raise ValueError(f"Text/image embedding dimension mismatch for {dataset}/{category}")
            feature_mean = train["global_features"].astype(np.float64).mean(axis=0)
            prior_mean_logit = float(prior_mean @ delta_text / temperature)
            residual = float((feature_mean - prior_mean) @ delta_text / temperature)
            covariance_variance = float(delta_text @ prior_covariance @ delta_text)
            prior_sigma = float(np.sqrt(max(covariance_variance, 0.0)) / temperature)
            prior_q99 = prior_mean_logit + Z_99 * prior_sigma
            prior_q95 = prior_mean_logit + Z_95 * prior_sigma
        q95 = float(np.quantile(normal_global[category], 0.95))
        q99 = float(np.quantile(normal_global[category], 0.99))
        q95_interval = _quantile_interval(normal_global[category], 0.95, bootstrap, rng)
        q99_interval = _quantile_interval(normal_global[category], 0.99, bootstrap, rng)
        q99_maxpool = float(np.quantile(normal_maxpool[category], 0.99))

        anomaly_values = np.concatenate([test_normal["global_logits"], test_anomaly["global_logits"]])
        anomaly_labels = np.r_[
            np.zeros(test_normal["global_logits"].size, dtype=np.int64),
            np.ones(test_anomaly["global_logits"].size, dtype=np.int64),
        ]
        auc_global = float(roc_auc_score(anomaly_labels, anomaly_values)) if np.unique(anomaly_labels).size == 2 else float("nan")
        max_values = np.concatenate([test_normal["image_max_logits"], test_anomaly["image_max_logits"]])
        auc_maxpool = float(roc_auc_score(anomaly_labels, max_values)) if np.unique(anomaly_labels).size == 2 else float("nan")
        per_category.append(
            {
                "dataset": dataset,
                "category": category,
                "n_train_normal": int(normal_global[category].size),
                "q95_global": q95,
                "q95_ci_low": q95_interval[0],
                "q95_ci_high": q95_interval[1],
                "q99_global": q99,
                "q99_ci_low": q99_interval[0],
                "q99_ci_high": q99_interval[1],
                "q99_maxpool": q99_maxpool,
                "prior_mean_logit": prior_mean_logit,
                "observed_mean_logit": observed_mean,
                "mean_decomposition_error": observed_mean - prior_mean_logit - residual if prior_mean_logit is not None else None,
                "visual_residual_mean_logit": residual,
                "prior_sigma_logit": prior_sigma,
                "gaussian_prior_q95": prior_q95,
                "gaussian_prior_q99": prior_q99,
                "delta_text_norm": float(np.linalg.norm(delta_text)) if delta_text is not None else None,
                "delta_covariance_scale": float(np.sqrt(max(covariance_variance, 0.0))) if covariance_variance is not None else None,
                "test_auroc_global": auc_global,
                "test_auroc_maxpool": auc_maxpool,
            }
        )

    categories = [row["category"] for row in per_category]
    if len(categories) < 3:
        raise ValueError(f"Only {len(categories)} categories have usable training-normal scores for {dataset}")
    fpr_rows = []
    score_groups = [("global", normal_global), ("maxpool", normal_maxpool)]
    if prior_mean is not None:
        prior_by_category = {row["category"]: row["prior_mean_logit"] for row in per_category}
        score_groups.extend(
            [
                (
                    "global_prior_centered",
                    {category: values - prior_by_category[category] for category, values in normal_global.items()},
                ),
                (
                    "maxpool_prior_centered",
                    {category: values - prior_by_category[category] for category, values in normal_maxpool.items()},
                ),
            ]
        )
    for score_type, groups in score_groups:
        for heldout in categories:
            calibration = {name: groups[name] for name in categories if name != heldout}
            threshold, calibration_fpr = _threshold_for_macro_fpr(calibration)
            heldout_fpr = float(np.mean(groups[heldout] > threshold))
            fpr_rows.append(
                {
                    "dataset": dataset,
                    "score_type": score_type,
                    "category": heldout,
                    "threshold_logit": threshold,
                    "calibration_macro_fpr": calibration_fpr,
                    "heldout_fpr": heldout_fpr,
                    "n_heldout_normal": int(groups[heldout].size),
                }
            )

    q99_targets = np.asarray([row["q99_global"] for row in per_category], dtype=np.float64)
    loco_r2 = None
    if prior_mean is not None:
        loco_features = np.asarray(
            [
                [row["prior_mean_logit"], row["delta_text_norm"], row["prior_sigma_logit"]]
                for row in per_category
            ],
            dtype=np.float64,
        )
        loco_r2, loco_predictions = _loco_r2(loco_features, q99_targets)
        for row, prediction in zip(per_category, loco_predictions, strict=True):
            row["loco_predicted_q99"] = float(prediction)
            row["loco_q99_error"] = float(row["q99_global"] - prediction)

    feature_values = {}
    if prior_mean is not None:
        feature_values = {
            "dot_mu_delta": np.asarray([row["prior_mean_logit"] for row in per_category]),
            "delta_text_norm": np.asarray([row["delta_text_norm"] for row in per_category]),
            "sqrt_delta_cov_delta": np.asarray([row["delta_covariance_scale"] for row in per_category]),
        }
    correlation_rows = []
    for feature_name, values in feature_values.items():
        for target_name in ("q95_global", "q99_global"):
            target_values = np.asarray([row[target_name] for row in per_category])
            quantile = 0.95 if target_name == "q95_global" else 0.99
            coefficient, lower, upper = _bootstrap_spearman(
                values,
                target_values,
                bootstrap,
                rng,
                [normal_global[category] for category in categories],
                quantile,
            )
            correlation_rows.append(
                {
                    "dataset": dataset,
                    "feature": feature_name,
                    "target": target_name,
                    "spearman_rho": coefficient,
                    "ci_low": lower,
                    "ci_high": upper,
                    "n_categories": len(per_category),
                }
            )

    mean_decomposition = None
    if prior_mean is not None:
        predicted_means = np.asarray([row["prior_mean_logit"] for row in per_category], dtype=np.float64)
        observed_means = np.asarray([row["observed_mean_logit"] for row in per_category], dtype=np.float64)
        residual_means = observed_means - predicted_means
        observed_variance = float(np.var(observed_means))
        direct_error = observed_means - predicted_means
        total_sum_squares = float(np.sum((observed_means - observed_means.mean()) ** 2))
        mean_decomposition = {
            "prior_component_variance": float(np.var(predicted_means)),
            "visual_residual_variance": float(np.var(residual_means)),
            "prior_residual_covariance": float(np.cov(predicted_means, residual_means, ddof=0)[0, 1]),
            "observed_mean_variance": observed_variance,
            "prior_component_variance_ratio": (
                float(np.var(predicted_means) / observed_variance)
                if observed_variance > 0 else float("nan")
            ),
            "prior_direct_prediction_r2": (
                float(1.0 - np.sum(direct_error**2) / total_sum_squares)
                if total_sum_squares > 0 else float("nan")
            ),
            "prior_vs_observed_mean_spearman": float(spearmanr(predicted_means, observed_means).statistic),
            "max_identity_error": float(
                max(abs(row["mean_decomposition_error"]) for row in per_category)
            ),
        }

    _write_csv(output_dir / f"{dataset}_per_category.csv", per_category)
    _write_csv(output_dir / f"{dataset}_loco_fpr.csv", fpr_rows)
    _write_csv(output_dir / f"{dataset}_spearman.csv", correlation_rows)
    _plot_fpr(dataset, fpr_rows, output_dir)
    if prior_mean is not None:
        _plot_decomposition(dataset, per_category, output_dir)
        _plot_q99(dataset, per_category, output_dir)

    global_fprs = [row["heldout_fpr"] for row in fpr_rows if row["score_type"] == "global"]
    centered_fprs = [row["heldout_fpr"] for row in fpr_rows if row["score_type"] == "global_prior_centered"]
    min_fpr = float(min(global_fprs))
    max_fpr = float(max(global_fprs))
    phenomenon = "strong" if min_fpr <= 0.01 and max_fpr >= 0.40 else "review_range_and_uncertainty"
    return {
        "dataset": dataset,
        "category_count": len(per_category),
        "global_loco_fpr_min": min_fpr,
        "global_loco_fpr_max": max_fpr,
        "global_prior_centered_loco_fpr_min": float(min(centered_fprs)) if centered_fprs else None,
        "global_prior_centered_loco_fpr_max": float(max(centered_fprs)) if centered_fprs else None,
        "worst_category_fpr_change_after_centering": float(max(centered_fprs) - max_fpr) if centered_fprs else None,
        "global_fpr_phenomenon": phenomenon,
        "q99_loco_r2": loco_r2,
        "mean_decomposition": mean_decomposition,
        "mean_decomposition_max_abs_error": (
            max(abs(row["mean_decomposition_error"]) for row in per_category)
            if prior_mean is not None else None
        ),
        "per_category": per_category,
    }


def run_stage1_analysis(args) -> None:
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache).expanduser().resolve()
    if args.fpr_only and args.prior is not None:
        raise ValueError("Use either --fpr-only or --prior, not both")
    if not args.fpr_only and args.prior is None:
        raise ValueError("Provide --prior for the full analysis or select --fpr-only for the first decision point")
    prior_mean = None
    prior_covariance = None
    prior_available = args.prior is not None
    if args.prior is not None and not Path(args.prior).expanduser().is_file():
        raise FileNotFoundError(f"ImageNet prior not found: {args.prior}")
    if prior_available:
        prior_path = Path(args.prior).expanduser().resolve()
        _validate_prior_checkpoint(prior_path, cache_root, args.datasets)
        prior_mean, prior_covariance = _load_prior(prior_path)
    else:
        for dataset in args.datasets:
            run = json.loads((cache_root / dataset / "run.json").read_text(encoding="utf-8"))
            if run.get("is_smoke", False):
                raise ValueError(f"{dataset} feature cache is a limited smoke run, not a full dataset cache")
    summaries = [
        _analyze_dataset(
            dataset, cache_root, prior_mean, prior_covariance, output_dir,
            args.bootstrap, args.seed,
            float(json.loads((cache_root / dataset / "run.json").read_text(encoding="utf-8"))["model"]["temperature"]),
        )
        for dataset in args.datasets
    ]
    for summary in summaries:
        summary["prior_available"] = prior_available
    summary_path = output_dir / "stage1_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    for summary in summaries:
        print(
            f"{summary['dataset']}: global LOCO FPR range "
            f"{summary['global_loco_fpr_min']:.3f}–{summary['global_loco_fpr_max']:.3f}"
            + (
                f"; after prior centering worst FPR={summary['global_prior_centered_loco_fpr_max']:.3f}; "
                f"q99 LOCO R²={summary['q99_loco_r2']:.3f}; "
                f"mean decomposition max error={summary['mean_decomposition_max_abs_error']:.3g}"
                if prior_available else "; prior decomposition skipped"
            )
        )
    print(f"Saved Stage 1 tables and figures under {output_dir}")
