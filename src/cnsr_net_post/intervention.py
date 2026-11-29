"""Stage 2 fixed-image prompt intervention analysis."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cnsr-net-post-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.stats import linregress, pearsonr, spearmanr

from .analysis import Z_95, Z_99, _threshold_for_macro_fpr
from .model import WinCLIPEncoder
from .prompts import create_prompt_ensemble


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_cache(cache_root: Path, dataset: str, split: str, category: str) -> list[dict]:
    directory = cache_root / dataset / split / category
    shards = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in sorted(directory.glob("part-*.pt"))
    ]
    return shards


def _load_prior(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"ImageNet prior not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        return data["mean"].astype(np.float64), data["covariance"].astype(np.float64)


def _typo(value: str) -> str:
    characters = list(value)
    letters = [index for index, character in enumerate(characters) if character.isalpha()]
    if len(letters) < 4:
        return value + "x"
    middle = len(letters) // 2
    for offset in range(len(letters)):
        left_position = max(0, min(len(letters) - 2, middle - offset // 2))
        left, right = letters[left_position], letters[left_position + 1]
        if characters[left] != characters[right]:
            characters[left], characters[right] = characters[right], characters[left]
            return "".join(characters)
    return value + "x"


def _variant_replacements(
    dataset: str,
    categories: list[str],
    variant_config: dict,
) -> dict[str, dict[str, str]]:
    aliases = variant_config.get("synonyms", {}).get(dataset, {})
    hypernyms = variant_config.get("hypernyms", {}).get(dataset, {})
    replacements: dict[str, dict[str, str]] = {}
    display_names = {category: " ".join(category.replace("_", " ").split()) for category in categories}
    for category_index, category in enumerate(categories):
        class_name = " ".join(category.replace("_", " ").split())
        cyclic_other = categories[(category_index + 1) % len(categories)]
        values = {
            "correct": class_name,
            "object": "object",
            "other_category": display_names[cyclic_other],
            "misspelling": _typo(class_name),
            "random_string": str(variant_config.get("random_string", "vexlor")),
        }
        values.update(
            {
                f"other_category__{other_category}": other_name
                for other_category, other_name in display_names.items()
                if other_category != category
            }
        )
        if category in aliases:
            values["synonym"] = str(aliases[category])
        if category in hypernyms:
            values["hypernym"] = str(hypernyms[category])
        replacements[category] = values
    return replacements


def _save_prompt_features(features: dict, path: Path, encoder: WinCLIPEncoder) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **features,
        "backbone": encoder.backbone,
        "weight_sha256": encoder.weight_sha256,
        "temperature": encoder.temperature,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _score_shards(shards: list[dict], delta_text: torch.Tensor, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    global_scores: list[np.ndarray] = []
    image_max_scores: list[np.ndarray] = []
    for shard in shards:
        delta = delta_text.to(dtype=torch.float32)
        global_logits = shard["global_features"] @ delta / temperature
        patch_logits = shard["patch_features"] @ delta / temperature
        window_logits = [value @ delta / temperature for value in shard["window_features"].values()]
        local_max = torch.stack([patch_logits.amax(dim=1), *(value.amax(dim=1) for value in window_logits)]).amax(dim=0)
        image_max = torch.maximum(global_logits, local_max)
        keep = torch.tensor(
            [row["split"] == "train" and int(row["label"]) == 0 for row in shard["records"]],
            dtype=torch.bool,
        )
        global_scores.append(global_logits[keep].numpy())
        image_max_scores.append(image_max[keep].numpy())
    return np.concatenate(global_scores), np.concatenate(image_max_scores)


def _paired_bootstrap_interval(
    baseline: np.ndarray,
    comparison: np.ndarray,
    statistic: str,
    quantile: float,
    count: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    if count < 1 or baseline.size < 2:
        return float("nan"), float("nan")
    indices = rng.integers(0, baseline.size, size=(count, baseline.size))
    if statistic == "mean":
        differences = comparison[indices].mean(axis=1) - baseline[indices].mean(axis=1)
    else:
        differences = np.quantile(comparison[indices], quantile, axis=1) - np.quantile(baseline[indices], quantile, axis=1)
    return tuple(float(value) for value in np.quantile(differences, [0.025, 0.975]))


def _prediction_fit(rows: list[dict], bootstrap: int, rng: np.random.Generator) -> dict:
    tested_rows = [row for row in rows if row["variant_type"] != "correct"]
    categories = sorted({row["category"] for row in tested_rows})
    grouped = {
        category: [row for row in tested_rows if row["category"] == category]
        for category in categories
    }

    def calculate(selected_groups: list[list[dict]]) -> tuple[float, float, float]:
        selected_rows = [row for group in selected_groups for row in group]
        predicted = np.asarray([row["predicted_delta_q99_global"] for row in selected_rows], dtype=np.float64)
        observed = np.asarray([row["actual_delta_q99_global"] for row in selected_rows], dtype=np.float64)
        if predicted.size < 3 or np.ptp(predicted) < 1e-12 or np.ptp(observed) < 1e-12:
            return float("nan"), float("nan"), float("nan")
        pearson = float(pearsonr(predicted, observed).statistic)
        spearman = float(spearmanr(predicted, observed).statistic)
        mse_difference = float(np.mean((observed - predicted) ** 2) - np.mean(observed**2))
        regression = linregress(predicted, observed)
        return (
            pearson,
            spearman,
            mse_difference,
            float(regression.slope),
            float(regression.intercept),
        )

    observed_stats = calculate([grouped[category] for category in categories])
    bootstrap_stats = []
    for _ in range(bootstrap):
        sampled_categories = rng.choice(categories, size=len(categories), replace=True)
        bootstrap_stats.append(calculate([grouped[category] for category in sampled_categories]))
    values = np.asarray(bootstrap_stats, dtype=np.float64)
    intervals = np.nanquantile(values, [0.025, 0.975], axis=0)
    return {
        "pearson_r": observed_stats[0],
        "pearson_ci_low": float(intervals[0, 0]),
        "pearson_ci_high": float(intervals[1, 0]),
        "spearman_rho": observed_stats[1],
        "spearman_ci_low": float(intervals[0, 1]),
        "spearman_ci_high": float(intervals[1, 1]),
        "mse_predicted_minus_zero": observed_stats[2],
        "mse_difference_ci_low": float(intervals[0, 2]),
        "mse_difference_ci_high": float(intervals[1, 2]),
        "linear_slope": observed_stats[3],
        "linear_slope_ci_low": float(intervals[0, 3]),
        "linear_slope_ci_high": float(intervals[1, 3]),
        "linear_intercept": observed_stats[4],
        "linear_intercept_ci_low": float(intervals[0, 4]),
        "linear_intercept_ci_high": float(intervals[1, 4]),
        "n_interventions": len(tested_rows),
        "n_category_clusters": len(categories),
        "bootstrap_replicates": bootstrap,
    }


def _plot_shift(
    rows: list[dict],
    output: Path,
    dataset: str,
    bootstrap: int,
    rng: np.random.Generator,
) -> dict:
    baseline = np.asarray([row["predicted_delta_q99_global"] for row in rows], dtype=np.float64)
    observed = np.asarray([row["actual_delta_q99_global"] for row in rows], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(6.2, 5.5))
    variants = sorted({row["variant_type"] for row in rows})
    palette = plt.get_cmap("tab10")
    for index, variant in enumerate(variants):
        selected = [row for row in rows if row["variant_type"] == variant]
        x_values = np.asarray([row["predicted_delta_q99_global"] for row in selected])
        y_values = np.asarray([row["actual_delta_q99_global"] for row in selected])
        lower = np.asarray([row["actual_delta_q99_ci_low"] for row in selected])
        upper = np.asarray([row["actual_delta_q99_ci_high"] for row in selected])
        axis.errorbar(
            x_values,
            y_values,
            yerr=np.vstack([y_values - lower, upper - y_values]),
            fmt="o",
            markersize=3.5,
            capsize=1,
            alpha=0.72,
            color=palette(index % 10),
            label=variant,
        )
    lower = float(min(baseline.min(), observed.min()))
    upper = float(max(baseline.max(), observed.max()))
    axis.plot([lower, upper], [lower, upper], color="#555555", linestyle="--", linewidth=1)
    axis.axhline(0, color="#aaaaaa", linewidth=0.8)
    axis.axvline(0, color="#aaaaaa", linewidth=0.8)
    axis.set_xlabel("Predicted Δq99 from ImageNet prior")
    axis.set_ylabel("Observed Δq99 in fixed normal images")
    axis.set_title(f"{dataset}: fixed-image prompt intervention")
    axis.legend(frameon=False, fontsize=8, ncols=2)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    fit = _prediction_fit(rows, bootstrap, rng)
    tested_rows = [row for row in rows if row["variant_type"] != "correct"]
    predicted_tested = np.asarray(
        [row["predicted_delta_q99_global"] for row in tested_rows], dtype=np.float64
    )
    observed_tested = np.asarray(
        [row["actual_delta_q99_global"] for row in tested_rows], dtype=np.float64
    )
    fit["rmse_vs_diagonal"] = float(np.sqrt(np.mean((observed_tested - predicted_tested) ** 2)))
    fit["rmse_vs_zero_shift"] = float(np.sqrt(np.mean(observed_tested**2)))
    return fit


def _plot_observed_shifts(rows: list[dict], output: Path, dataset: str) -> dict:
    variants = sorted({row["variant_type"] for row in rows})
    palette = plt.get_cmap("tab10")
    figure, axis = plt.subplots(figsize=(max(8, 1.0 * len(variants)), 5.5))
    box_data = []
    for index, variant in enumerate(variants):
        selected = [row for row in rows if row["variant_type"] == variant]
        box_data.append([row["actual_delta_q99_global"] for row in selected])
    boxes = axis.boxplot(box_data, patch_artist=True, showfliers=False)
    for index, box in enumerate(boxes["boxes"]):
        box.set_facecolor(palette(index % 10))
        box.set_alpha(0.65)
    axis.axhline(0, color="#555555", linestyle="--", linewidth=1)
    axis.set_xticks(range(1, len(variants) + 1), variants, rotation=35, ha="right")
    axis.set_ylabel("Observed change in normal-image q99 logit")
    axis.set_title(f"{dataset}: prompt changes with fixed images")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    observed = np.asarray([row["actual_delta_q99_global"] for row in rows])
    excludes_zero = [row for row in rows if row["actual_delta_q99_ci_low"] > 0 or row["actual_delta_q99_ci_high"] < 0]
    return {
        "n_interventions": int(len(rows)),
        "mean_absolute_q99_shift": float(np.mean(np.abs(observed))),
        "ci_excludes_zero_count": len(excludes_zero),
        "variant_type_medians": {
            variant: float(np.median(values))
            for variant, values in zip(variants, box_data, strict=True)
        },
    }


def _analyze_intervention_dataset(
    dataset: str,
    cache_root: Path,
    prior_mean: np.ndarray | None,
    prior_covariance: np.ndarray | None,
    encoder: WinCLIPEncoder,
    variant_config: dict,
    output_dir: Path,
    bootstrap: int,
    fit_bootstrap: int,
    seed: int,
    requested_categories: list[str] | None = None,
) -> dict:
    run_metadata = json.loads((cache_root / dataset / "run.json").read_text(encoding="utf-8"))
    all_categories = set(run_metadata["categories"])
    requested = set(requested_categories or [])
    missing = requested - all_categories
    if missing:
        raise ValueError(f"Unknown {dataset} cache categories: {sorted(missing)}")
    categories = sorted(all_categories & requested) if requested else sorted(all_categories)
    if len(categories) < 3:
        raise ValueError(f"{dataset} prompt-intervention FPR analysis requires at least three categories")
    replacements_by_category = _variant_replacements(dataset, categories, variant_config)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    scores_by_prompt: dict[str, dict[str, np.ndarray]] = {}
    variant_keys = sorted({name for values in replacements_by_category.values() for name in values})
    variant_names = sorted({name.split("__", maxsplit=1)[0] for name in variant_keys})
    text_features_by_name: dict[str, dict] = {}
    base_text_by_category: dict[str, dict] = {}
    for category in categories:
        text_path = cache_root / dataset / "text_features" / f"{category}.pt"
        text_features = torch.load(text_path, map_location="cpu", weights_only=False)
        base_text_by_category[category] = text_features
        text_features_by_name.setdefault(text_features["class_name"], text_features)

    for category in categories:
        shards = _load_cache(cache_root, dataset, "train", category)
        if not shards:
            raise FileNotFoundError(f"No cached training features for {dataset}/{category}")
        base_text = base_text_by_category[category]
        base_delta = base_text["delta_text"].float()
        base_global, base_maxpool = _score_shards(shards, base_delta, encoder.temperature)
        if prior_mean is not None and prior_covariance is not None:
            base_delta_numpy = base_delta.numpy().astype(np.float64)
            base_prior_mean = float(prior_mean @ base_delta_numpy / encoder.temperature)
            base_prior_sigma = float(
                np.sqrt(max(base_delta_numpy @ prior_covariance @ base_delta_numpy, 0.0))
                / encoder.temperature
            )
            base_predicted_q99 = base_prior_mean + Z_99 * base_prior_sigma
            base_predicted_q95 = base_prior_mean + Z_95 * base_prior_sigma
        else:
            base_prior_mean = None
            base_prior_sigma = None
            base_predicted_q99 = None
            base_predicted_q95 = None

        for variant_key in variant_keys:
            replacement = replacements_by_category[category].get(variant_key)
            if replacement is None:
                continue
            variant = variant_key.split("__", maxsplit=1)[0]
            replacement_category = variant_key.split("__", maxsplit=1)[1] if "__" in variant_key else ""
            if variant == "correct":
                delta = base_delta
                prompt_features = base_text
            else:
                prompt_features = text_features_by_name.get(replacement)
                if prompt_features is None:
                    normal_prompts, anomalous_prompts = create_prompt_ensemble(replacement)
                    prompt_features = encoder.encode_prompt_prototypes(
                        replacement, normal_prompts, anomalous_prompts
                    )
                    text_features_by_name[replacement] = prompt_features
                delta = prompt_features["delta_text"].float().cpu()
            _save_prompt_features(
                prompt_features,
                output_dir / dataset / "prompt_embeddings" / category / f"{variant_key}.pt",
                encoder,
            )
            global_scores, maxpool_scores = _score_shards(shards, delta, encoder.temperature)
            delta_numpy = delta.numpy().astype(np.float64)
            if prior_mean is not None and prior_covariance is not None:
                prior_center = float(prior_mean @ delta_numpy / encoder.temperature)
                prior_sigma = float(
                    np.sqrt(max(delta_numpy @ prior_covariance @ delta_numpy, 0.0))
                    / encoder.temperature
                )
                predicted_q99 = prior_center + Z_99 * prior_sigma
                predicted_q95 = prior_center + Z_95 * prior_sigma
                predicted_delta_mean = prior_center - base_prior_mean
                predicted_delta_q99 = predicted_q99 - base_predicted_q99
                predicted_delta_q95 = predicted_q95 - base_predicted_q95
            else:
                prior_center = None
                prior_sigma = None
                predicted_q99 = None
                predicted_q95 = None
                predicted_delta_mean = None
                predicted_delta_q99 = None
                predicted_delta_q95 = None
            q95_global = float(np.quantile(global_scores, 0.95))
            q99_global = float(np.quantile(global_scores, 0.99))
            q99_maxpool = float(np.quantile(maxpool_scores, 0.99))
            q95_interval = _paired_bootstrap_interval(base_global, global_scores, "quantile", 0.95, bootstrap, rng)
            q99_interval = _paired_bootstrap_interval(base_global, global_scores, "quantile", 0.99, bootstrap, rng)
            mean_interval = _paired_bootstrap_interval(base_global, global_scores, "mean", 0.5, bootstrap, rng)
            scores_by_prompt.setdefault(variant_key, {})[category] = global_scores
            rows.append(
                {
                    "dataset": dataset,
                    "category": category,
                    "variant": variant,
                    "variant_type": variant,
                    "variant_key": variant_key,
                    "replacement_category": replacement_category,
                    "replacement": replacement,
                    "baseline_q99_global": float(np.quantile(base_global, 0.99)),
                    "n_normal_images": int(global_scores.size),
                    "q95_global": q95_global,
                    "q99_global": q99_global,
                    "q99_image_max": q99_maxpool,
                    "actual_delta_mean_global": float(np.mean(global_scores) - np.mean(base_global)),
                    "actual_delta_mean_ci_low": mean_interval[0],
                    "actual_delta_mean_ci_high": mean_interval[1],
                    "actual_delta_q95_global": q95_global - float(np.quantile(base_global, 0.95)),
                    "actual_delta_q95_ci_low": q95_interval[0],
                    "actual_delta_q95_ci_high": q95_interval[1],
                    "actual_delta_q99_global": q99_global - float(np.quantile(base_global, 0.99)),
                    "actual_delta_q99_ci_low": q99_interval[0],
                    "actual_delta_q99_ci_high": q99_interval[1],
                    "predicted_delta_mean_global": predicted_delta_mean,
                    "predicted_q95_global": predicted_q95,
                    "predicted_q99_global": predicted_q99,
                    "predicted_delta_q99_global": predicted_delta_q99,
                    "predicted_delta_q95_global": predicted_delta_q95,
                    "delta_text_norm": float(np.linalg.norm(delta_numpy)),
                    "prior_mean_logit": prior_center,
                    "prior_sigma_logit": prior_sigma,
                }
            )

    # Use the shared baseline to show whether an object-only replacement reduces
    # the cross-category spread in normal-score tails.
    fpr_rows = []
    fpr_ranges = {}
    fpr_variance = {}
    for variant_key, category_scores in sorted(scores_by_prompt.items()):
        if len(category_scores) < 3:
            continue
        variant = variant_key.split("__", maxsplit=1)[0]
        replacement_category = variant_key.split("__", maxsplit=1)[1] if "__" in variant_key else ""
        heldout_fprs = []
        for category in categories:
            if category not in category_scores:
                continue
            calibration = {name: values for name, values in category_scores.items() if name != category}
            if not calibration:
                continue
            threshold, calibration_fpr = _threshold_for_macro_fpr(calibration)
            heldout = float(np.mean(category_scores[category] > threshold))
            heldout_fprs.append(heldout)
            fpr_rows.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "variant_type": variant,
                    "variant_key": variant_key,
                    "replacement_category": replacement_category,
                    "category": category,
                    "threshold_logit": threshold,
                    "calibration_macro_fpr": calibration_fpr,
                    "heldout_fpr": heldout,
                }
            )
        if heldout_fprs:
            fpr_variance[variant_key] = float(np.var(heldout_fprs))
            fpr_ranges[variant_key] = {
                "min": float(min(heldout_fprs)),
                "max": float(max(heldout_fprs)),
                "variance": fpr_variance[variant_key],
                "n_categories": len(heldout_fprs),
            }
        else:
            fpr_variance[variant_key] = None

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / f"{dataset}_prompt_shifts.csv", rows)
    _write_csv(output_dir / f"{dataset}_prompt_loco_fpr.csv", fpr_rows)
    if prior_mean is not None:
        figure_stats = _plot_shift(
            rows,
            output_dir / f"{dataset}_prompt_shift.png",
            dataset,
            fit_bootstrap,
            rng,
        )
        observed_stats = None
    else:
        figure_stats = None
        observed_stats = _plot_observed_shifts(
            rows, output_dir / f"{dataset}_prompt_observed_shift.png", dataset
        )
    q99_spread = {}
    for variant in ("correct", "object"):
        variant_rows = [row for row in rows if row["variant"] == variant]
        q99_spread[variant] = (
            float(np.std([row["q99_global"] for row in variant_rows]))
            if len(variant_rows) == len(categories)
            else None
        )
    summary = {
        "dataset": dataset,
        "categories": categories,
        "variant_names": variant_names,
        "prompt_prediction_fit": figure_stats,
        "observed_prompt_effect": observed_stats,
        "cross_category_q99_std": q99_spread,
        "loco_fpr_variance": fpr_variance,
        "loco_fpr_range": fpr_ranges,
        "prompt_embeddings_directory": str(output_dir / dataset / "prompt_embeddings"),
        "object_prompt_q99_std": q99_spread.get("object"),
        "correct_prompt_q99_std": q99_spread.get("correct"),
        "object_prompt_loco_fpr_variance": fpr_variance.get("object"),
        "correct_prompt_loco_fpr_variance": fpr_variance.get("correct"),
        "object_vs_correct_loco_fpr_variance_change": (
            fpr_variance["object"] - fpr_variance["correct"]
            if fpr_variance.get("object") is not None and fpr_variance.get("correct") is not None
            else None
        ),
        "object_vs_correct_q99_spread_change": (
            q99_spread["object"] - q99_spread["correct"]
            if q99_spread.get("object") is not None and q99_spread.get("correct") is not None
            else None
        ),
        "interpretation": "Object-neutral results use the same WinCLIP prompt ensemble with the noun 'object'; they are not AnomalyCLIP model results.",
    }
    return summary


def run_intervention(args) -> None:
    cache_root = Path(args.cache).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    variant_config_path = Path(args.variants).expanduser().resolve()
    variant_config = yaml.safe_load(variant_config_path.read_text(encoding="utf-8")) or {}
    variant_config_sha256 = hashlib.sha256(variant_config_path.read_bytes()).hexdigest()
    encoder = WinCLIPEncoder(args.backbone, args.weights, args.device)
    prior_mean = None
    prior_covariance = None
    if args.prior:
        prior_path = Path(args.prior).expanduser().resolve()
        prior_mean, prior_covariance = _load_prior(prior_path)
        with np.load(prior_path, allow_pickle=False) as data:
            if str(data["backbone"].item()) != encoder.backbone:
                raise ValueError("ImageNet prior backbone differs from the intervention checkpoint")
            if str(data["weight_sha256"].item()) != encoder.weight_sha256:
                raise ValueError("ImageNet prior checkpoint differs from the intervention checkpoint")
            if str(data["split"].item()) != "ImageNet validation":
                raise ValueError("The prior was not estimated from ImageNet validation images")
            if int(data["count"].item()) != 50000:
                raise ValueError(f"ImageNet validation prior must contain 50,000 images, found {int(data['count'].item())}")
            if "is_smoke" in data and bool(data["is_smoke"].item()):
                raise ValueError("A max-images ImageNet prior is a smoke-test artifact and cannot be used for Stage 2")
            if "physical_gpu" not in data:
                raise ValueError("ImageNet prior is missing physical-GPU provenance")
            if int(data["physical_gpu"].item()) == 1:
                raise ValueError("ImageNet prior was computed on excluded physical GPU 1")
    for dataset in args.datasets:
        run = json.loads((cache_root / dataset / "run.json").read_text(encoding="utf-8"))
        if run.get("is_smoke", False):
            raise ValueError(f"{dataset} feature cache is a limited smoke run, not a full dataset cache")
        model_metadata = run["model"]
        if model_metadata.get("physical_gpu") is None:
            raise ValueError(f"{dataset} feature cache is missing physical-GPU provenance")
        if int(model_metadata["physical_gpu"]) == 1:
            raise ValueError(f"{dataset} feature cache was computed on excluded physical GPU 1")
        if encoder.weight_sha256 != model_metadata["weight_sha256"]:
            raise ValueError(f"Intervention checkpoint differs from {dataset} cached image features")
        if encoder.backbone != model_metadata["backbone"] or encoder.temperature != model_metadata["temperature"]:
            raise ValueError(f"Intervention model settings differ from {dataset} feature cache")

    summaries = [
        _analyze_intervention_dataset(
            dataset, cache_root, prior_mean, prior_covariance, encoder,
            variant_config, output_dir, args.bootstrap, args.fit_bootstrap, args.seed,
            args.categories,
        )
        for dataset in args.datasets
    ]
    for summary in summaries:
        summary["prior_available"] = prior_mean is not None
        summary["variant_config_path"] = str(variant_config_path)
        summary["variant_config_sha256"] = variant_config_sha256
        summary["backbone"] = encoder.backbone
        summary["weight_sha256"] = encoder.weight_sha256
        summary["physical_gpu"] = encoder.physical_gpu
        summary["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    (output_dir / "stage2_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    for summary in summaries:
        if prior_mean is None:
            effect = summary["observed_prompt_effect"]
            print(
                f"{summary['dataset']}: {effect['n_interventions']} prompt/category comparisons, "
                f"mean |Δq99|={effect['mean_absolute_q99_shift']:.4g}, "
                f"paired intervals excluding zero={effect['ci_excludes_zero_count']}"
            )
        else:
            fit = summary["prompt_prediction_fit"]
            print(
                f"{summary['dataset']}: {fit['n_interventions']} prompt/category comparisons, "
                f"predicted-vs-observed Pearson r={fit['pearson_r']:.3f}, "
                f"object/correct q99 spread="
                f"{summary['object_prompt_q99_std']:.3g}/{summary['correct_prompt_q99_std']:.3g}"
            )
    print(f"Saved Stage 2 tables and figures under {output_dir}")
