"""Audit normal train/test score shifts and the shared preprocessing path."""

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
from PIL import Image
from scipy.stats import ks_2samp, ttest_ind
from scipy.stats import binomtest

from .analysis import _cached_categories, _load_category_shards, _records_for_label
from .data import ImageRecord, dataset_records
from .model import WinCLIPEncoder


QUANTILES = {"q95": 0.95, "q99": 0.99}
SCORE_FIELDS = {"global": "global_logits", "maxpool": "image_max_logits"}
WILSON_Z_95 = 1.959963984540054


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    if trials < 1:
        return float("nan"), float("nan")
    rate = successes / trials
    z_squared = WILSON_Z_95**2
    denominator = 1.0 + z_squared / trials
    center = (rate + z_squared / (2.0 * trials)) / denominator
    margin = WILSON_Z_95 * np.sqrt(
        rate * (1.0 - rate) / trials + z_squared / (4.0 * trials**2)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=np.float64)
    count = values.size
    order = np.argsort(values)
    ranked = values[order] * count / np.arange(1, count + 1)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1].clip(0.0, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def _q95_exchangeability_test(
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    observed_fpr: float,
    replicates: int,
    rng: np.random.Generator,
) -> dict:
    """Permutation test of train/test score exchangeability for q95 test FPR."""
    n_train = train_scores.size
    n_test = test_scores.size
    pooled = np.concatenate([train_scores, test_scores]).astype(np.float64, copy=False)
    assignments = np.argsort(rng.random((replicates, pooled.size)), axis=1)
    pseudo_train = pooled[assignments[:, :n_train]]
    pseudo_test = pooled[assignments[:, n_train:]]
    pseudo_thresholds = np.quantile(pseudo_train, 0.95, axis=1)
    null_fprs = np.mean(pseudo_test > pseudo_thresholds[:, None], axis=1)
    p_value = (1 + int(np.sum(null_fprs >= observed_fpr - 1e-12))) / (replicates + 1)
    return {
        "permutation_null_expected_q95_test_fpr": float(null_fprs.mean()),
        "permutation_null_q95_test_fpr_q025": float(np.quantile(null_fprs, 0.025)),
        "permutation_null_q95_test_fpr_q975": float(np.quantile(null_fprs, 0.975)),
        "q95_test_fpr_exchangeability_permutation_p": p_value,
        "exchangeability_permutation_replicates": replicates,
    }


def _read_scores(cache_root: Path, dataset: str, split: str, category: str, label: int) -> dict[str, np.ndarray]:
    shards = _load_category_shards(cache_root, dataset, split, category)
    return _records_for_label(shards, split, label)


def _distribution_rows(
    dataset: str,
    categories: list[str],
    train_by_category: dict[str, dict[str, np.ndarray]],
    test_by_category: dict[str, dict[str, np.ndarray]],
    calibration_sample_size: int,
    null_replicates: int,
    exchangeability_replicates: int,
    seed: int,
) -> list[dict]:
    rows = []
    for score_type, field in SCORE_FIELDS.items():
        score_type_rows = []
        for category in categories:
            train = train_by_category[category][field].astype(np.float64)
            test = test_by_category[category][field].astype(np.float64)
            if train.size < 2 or test.size < 2:
                continue
            row = {
                "dataset": dataset,
                "category": category,
                "score_type": score_type,
                "n_train_normal": int(train.size),
                "n_test_normal": int(test.size),
                "train_mean_logit": float(train.mean()),
                "test_mean_logit": float(test.mean()),
                "mean_difference_test_minus_train_logit": float(test.mean() - train.mean()),
                "train_std_logit": float(train.std(ddof=1)),
                "test_std_logit": float(test.std(ddof=1)),
                "test_train_std_ratio": float(test.std(ddof=1) / train.std(ddof=1)) if train.std(ddof=1) > 0 else float("nan"),
                "cohen_d_test_minus_train": float(
                    (test.mean() - train.mean())
                    / np.sqrt(((train.size - 1) * train.var(ddof=1) + (test.size - 1) * test.var(ddof=1))
                              / (train.size + test.size - 2))
                ) if train.size + test.size > 2 else float("nan"),
                "welch_t_p": float(ttest_ind(test, train, equal_var=False).pvalue),
                "ks_statistic": float(ks_2samp(train, test, alternative="two-sided", method="auto").statistic),
                "ks_p": float(ks_2samp(train, test, alternative="two-sided", method="auto").pvalue),
                "train_q50_logit": float(np.quantile(train, 0.50)),
                "test_q50_logit": float(np.quantile(test, 0.50)),
                "train_q95_logit": float(np.quantile(train, 0.95)),
                "test_q95_logit": float(np.quantile(test, 0.95)),
                "train_q99_logit": float(np.quantile(train, 0.99)),
                "test_q99_logit": float(np.quantile(test, 0.99)),
            }
            for name, quantile in QUANTILES.items():
                threshold = float(np.quantile(train, quantile))
                strict_count = int(np.sum(test > threshold))
                inclusive_count = int(np.sum(test >= threshold))
                low, high = _wilson_interval(strict_count, int(test.size))
                row.update(
                    {
                        f"train_{name}_threshold_logit": threshold,
                        f"test_fpr_at_train_{name}_strict_gt": strict_count / test.size,
                        f"test_fpr_at_train_{name}_inclusive_ge": inclusive_count / test.size,
                        f"test_ties_at_train_{name}_threshold": int(inclusive_count - strict_count),
                        f"test_fpr_at_train_{name}_wilson95_low": low,
                        f"test_fpr_at_train_{name}_wilson95_high": high,
                        f"test_fpr_at_train_{name}_binomial_upper_p": float(
                            binomtest(strict_count, int(test.size), p=1.0 - quantile, alternative="greater").pvalue
                        ),
                    }
                )
            if score_type == "global" and train.size >= calibration_sample_size:
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, sum(dataset.encode()), sum(category.encode())])
                )
                permutations = np.argsort(rng.random((null_replicates, train.size)), axis=1)
                subset_scores = train[permutations[:, :calibration_sample_size]]
                subset_q95_thresholds = np.quantile(subset_scores, 0.95, axis=1)
                sorted_train = np.sort(train)
                null_fpr = 1.0 - np.searchsorted(
                    sorted_train, subset_q95_thresholds, side="right"
                ) / train.size
                observed_subsample_fpr = np.mean(
                    test[None, :] > subset_q95_thresholds[:, None], axis=1
                )
                full_train_q95 = float(np.quantile(train, 0.95))
                median_subset_threshold = float(np.median(subset_q95_thresholds))
                train_std = float(train.std(ddof=1))
                row.update(
                    {
                        "calibration_sample_size_for_null_audit": calibration_sample_size,
                        "finite_sample_null_replicates": null_replicates,
                        "finite_sample_null_expected_fpr_from_train_ecdf": float(null_fpr.mean()),
                        "finite_sample_null_median_fpr_from_train_ecdf": float(np.median(null_fpr)),
                        "finite_sample_null_fpr_q025": float(np.quantile(null_fpr, 0.025)),
                        "finite_sample_null_fpr_q975": float(np.quantile(null_fpr, 0.975)),
                        "n200_median_threshold_logit": median_subset_threshold,
                        "n200_median_threshold_error_train_sd": (
                            (median_subset_threshold - full_train_q95) / train_std
                            if train_std > 0 else float("nan")
                        ),
                        "n200_expected_test_fpr_over_subsample_thresholds": float(observed_subsample_fpr.mean()),
                        "n200_median_test_fpr_over_subsample_thresholds": float(np.median(observed_subsample_fpr)),
                        "full_train_q95_test_fpr": float(np.mean(test > full_train_q95)),
                        "test_excess_over_finite_sample_null": float(observed_subsample_fpr.mean() - null_fpr.mean()),
                        "test_median_excess_over_finite_sample_null": float(
                            np.median(observed_subsample_fpr) - np.median(null_fpr)
                        ),
                        "test_excess_over_nominal_fpr": float(observed_subsample_fpr.mean() - 0.05),
                    }
                )
            elif score_type == "global":
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, sum(dataset.encode()), sum(category.encode())])
                )
            if score_type == "global":
                exchangeability = _q95_exchangeability_test(
                    train,
                    test,
                    float(row["test_fpr_at_train_q95_strict_gt"]),
                    exchangeability_replicates,
                    rng,
                )
                row.update(exchangeability)
            score_type_rows.append(row)
        ks_adjusted = _benjamini_hochberg([row["ks_p"] for row in score_type_rows])
        welch_adjusted = _benjamini_hochberg([row["welch_t_p"] for row in score_type_rows])
        for row, ks_fdr, welch_fdr in zip(score_type_rows, ks_adjusted, welch_adjusted, strict=True):
            row["ks_p_bh_fdr_within_dataset_score"] = ks_fdr
            row["welch_t_p_bh_fdr_within_dataset_score"] = welch_fdr
            row["ks_shift_significant_fdr_0_05"] = bool(ks_fdr < 0.05)
        for name in QUANTILES:
            fdr_values = _benjamini_hochberg(
                [row[f"test_fpr_at_train_{name}_binomial_upper_p"] for row in score_type_rows]
            )
            for row, fdr_value in zip(score_type_rows, fdr_values, strict=True):
                row[f"test_fpr_at_train_{name}_binomial_upper_p_bh_fdr"] = fdr_value
                row[f"test_fpr_at_train_{name}_excess_significant_fdr_0_05"] = bool(fdr_value < 0.05)
        if score_type == "global":
            exchangeability_fdr = _benjamini_hochberg(
                [row["q95_test_fpr_exchangeability_permutation_p"] for row in score_type_rows]
            )
            for row, fdr_value in zip(score_type_rows, exchangeability_fdr, strict=True):
                row["q95_test_fpr_exchangeability_permutation_p_bh_fdr"] = fdr_value
                row["q95_test_fpr_exchangeability_significant_fdr_0_05"] = bool(fdr_value < 0.05)
        rows.extend(score_type_rows)
    return rows


def _plot_shift(dataset: str, rows: list[dict], output_dir: Path) -> None:
    global_rows = [row for row in rows if row["score_type"] == "global"]
    categories = [row["category"] for row in global_rows]
    positions = np.arange(len(categories))
    figure, axis = plt.subplots(figsize=(max(8, 0.65 * len(categories)), 5.0))
    for position, row in zip(positions, global_rows, strict=True):
        axis.plot(
            [position - 0.12, position + 0.12],
            [row["train_mean_logit"], row["test_mean_logit"]],
            color="#888888",
            linewidth=1,
            zorder=1,
        )
    axis.scatter(positions - 0.12, [row["train_mean_logit"] for row in global_rows], color="#315a7d", label="train/good")
    axis.scatter(positions + 0.12, [row["test_mean_logit"] for row in global_rows], color="#df7a35", label="test/good")
    axis.set_xticks(positions, categories, rotation=45, ha="right")
    axis.set_ylabel("Global normal logit")
    axis.set_title(f"{dataset}: train/good and test/good category means")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_dir / f"{dataset}_normal_mean_shift.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(max(8, 0.65 * len(categories)), 5.0))
    fprs = [row["test_fpr_at_train_q95_strict_gt"] for row in global_rows]
    lows = np.minimum(fprs, [row["test_fpr_at_train_q95_wilson95_low"] for row in global_rows])
    highs = np.maximum(fprs, [row["test_fpr_at_train_q95_wilson95_high"] for row in global_rows])
    axis.errorbar(
        positions,
        fprs,
        yerr=np.vstack([np.asarray(fprs) - np.asarray(lows), np.asarray(highs) - np.asarray(fprs)]),
        fmt="o",
        color="#df7a35",
        capsize=2,
    )
    axis.axhline(0.05, color="#315a7d", linestyle="--", linewidth=1, label="nominal 5%")
    axis.set_xticks(positions, categories, rotation=45, ha="right")
    axis.set_ylabel("Test-normal FPR at training q95 threshold")
    axis.set_title(f"{dataset}: independent test-normal false positives")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_dir / f"{dataset}_normal_test_fpr.png", dpi=180)
    plt.close(figure)


def _verify_preprocessing(
    dataset: str,
    data_root: str,
    cache_root: Path,
    categories: list[str],
    encoder: WinCLIPEncoder,
    image_count: int,
) -> dict:
    if image_count < 1:
        raise ValueError("--verify-images-per-split must be positive")
    all_records = dataset_records(data_root, dataset)
    by_category_split: dict[tuple[str, str], list[ImageRecord]] = {}
    for record in all_records:
        if record.category in categories and record.label == 0:
            by_category_split.setdefault((record.category, record.split), []).append(record)

    maximum_feature_difference = 0.0
    comparisons = 0
    transformed_shapes = set()
    deterministic = True
    for category in categories:
        selected_records = []
        cached_features = []
        for split in ("train", "test"):
            split_records = by_category_split.get((category, split), [])[:image_count]
            if not split_records:
                continue
            wanted = {record.image_path for record in split_records}
            found = {}
            for shard in sorted((cache_root / dataset / split / category).glob("part-*.pt")):
                payload = torch.load(shard, map_location="cpu", weights_only=False)
                for index, metadata in enumerate(payload["records"]):
                    path = metadata["image_path"]
                    if path in wanted:
                        found[path] = payload["global_features"][index]
                if len(found) == len(wanted):
                    break
            if len(found) != len(wanted):
                raise RuntimeError(f"Could not locate cached features for {dataset}/{category}/{split}")
            for record in split_records:
                with Image.open(record.image_path) as image:
                    first = encoder.preprocess(image.convert("RGB"))
                    with Image.open(record.image_path) as repeated_image:
                        repeated = encoder.preprocess(repeated_image.convert("RGB"))
                deterministic = deterministic and torch.equal(first, repeated)
                transformed_shapes.add(tuple(first.shape))
                selected_records.append(record)
                cached_features.append(found[record.image_path])

        transformed = []
        for record in selected_records:
            with Image.open(record.image_path) as image:
                transformed.append(encoder.preprocess(image.convert("RGB")))
        if not transformed:
            continue
        fresh_features = encoder.encode_global_images(torch.stack(transformed)).cpu()
        cached_features_tensor = torch.stack(cached_features)
        difference = float((fresh_features - cached_features_tensor).abs().max())
        maximum_feature_difference = max(maximum_feature_difference, difference)
        comparisons += len(transformed)
    return {
        "dataset": dataset,
        "cache_preprocessing": json.loads((cache_root / dataset / "run.json").read_text(encoding="utf-8"))["model"]["image_preprocessing"],
        "rerun_preprocessing": repr(encoder.preprocess),
        "preprocessing_repr_matches_cache": (
            json.loads((cache_root / dataset / "run.json").read_text(encoding="utf-8"))["model"]["image_preprocessing"]
            == repr(encoder.preprocess)
        ),
        "deterministic_repeated_image_transform": deterministic,
        "transformed_shapes": [list(shape) for shape in sorted(transformed_shapes)],
        "cached_feature_recomputations": comparisons,
        "max_absolute_recomputed_global_feature_difference": maximum_feature_difference,
    }


def run_normal_shift_audit(args) -> None:
    cache_root = Path(args.cache).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder = WinCLIPEncoder(args.backbone, args.weights, args.device)
    if args.calibration_sample_size < 1 or args.null_replicates < 1:
        raise ValueError("Calibration sample size and null replicate count must be positive")
    if args.exchangeability_replicates < 1:
        raise ValueError("--exchangeability-replicates must be positive")
    dataset_summaries = []
    all_rows = []

    for dataset in args.datasets:
        run = json.loads((cache_root / dataset / "run.json").read_text(encoding="utf-8"))
        if run.get("is_smoke", False):
            raise ValueError(f"{dataset} feature cache is a smoke run, not a full dataset cache")
        cached_model = run["model"]
        if cached_model.get("physical_gpu") is None or int(cached_model["physical_gpu"]) == 1:
            raise ValueError(f"{dataset} cache lacks valid GPU provenance or was computed on excluded GPU 1")
        if cached_model["weight_sha256"] != encoder.weight_sha256:
            raise ValueError(f"Audit checkpoint does not match {dataset} cache")
        if cached_model["backbone"] != encoder.backbone:
            raise ValueError(f"Audit backbone does not match {dataset} cache")

        categories = sorted(_cached_categories(cache_root, dataset, "train") & _cached_categories(cache_root, dataset, "test"))
        train_by_category = {}
        test_by_category = {}
        for category in categories:
            train_by_category[category] = _read_scores(cache_root, dataset, "train", category, 0)
            test_by_category[category] = _read_scores(cache_root, dataset, "test", category, 0)
        rows = _distribution_rows(
            dataset,
            categories,
            train_by_category,
            test_by_category,
            args.calibration_sample_size,
            args.null_replicates,
            args.exchangeability_replicates,
            args.seed,
        )
        all_rows.extend(rows)
        _plot_shift(dataset, rows, output_dir)
        verification = _verify_preprocessing(
            dataset, args.data_root, cache_root, categories, encoder, args.verify_images_per_split
        )
        dataset_summaries.append(
            {
                "dataset": dataset,
                "category_count": len(categories),
                "preprocessing_verification": verification,
                "scores": {},
            }
        )
        summary = dataset_summaries[-1]
        for score_type in SCORE_FIELDS:
            score_rows = [row for row in rows if row["score_type"] == score_type]
            summary["scores"][score_type] = {
                "median_global_train_to_test_mean_difference_logit": float(
                    np.median([row["mean_difference_test_minus_train_logit"] for row in score_rows])
                ),
                "median_absolute_global_ks_statistic": float(
                    np.median([row["ks_statistic"] for row in score_rows])
                ),
                "categories_ks_fdr_significant": sum(bool(row["ks_shift_significant_fdr_0_05"]) for row in score_rows),
                "categories_train_q95_test_fpr_above_8_percent": sum(
                    float(row["test_fpr_at_train_q95_strict_gt"]) > 0.08 for row in score_rows
                ),
                "categories_q95_test_fpr_excess_bh_fdr_0_05": sum(
                    bool(row["test_fpr_at_train_q95_excess_significant_fdr_0_05"])
                    for row in score_rows
                ),
                "categories_q95_train_test_exchangeability_bh_fdr_0_05": sum(
                    bool(row.get("q95_test_fpr_exchangeability_significant_fdr_0_05", False))
                    for row in score_rows
                ),
                "median_test_fpr_at_train_q95": float(
                    np.median([row["test_fpr_at_train_q95_strict_gt"] for row in score_rows])
                ),
                "median_test_fpr_at_train_q99": float(
                    np.median([row["test_fpr_at_train_q99_strict_gt"] for row in score_rows])
                ),
            }
        print(
            f"{dataset}: preprocessing repr match="
            f"{verification['preprocessing_repr_matches_cache']}, "
            f"feature recomputations={verification['cached_feature_recomputations']}, "
            f"max feature difference={verification['max_absolute_recomputed_global_feature_difference']:.3g}"
        )

    _write_csv(output_dir / "normal_shift_by_category.csv", all_rows)
    finite_sample_rows = [
        row for row in all_rows
        if row["score_type"] == "global" and "finite_sample_null_expected_fpr_from_train_ecdf" in row
    ]
    _write_csv(output_dir / "finite_sample_q95_null_by_category.csv", finite_sample_rows)
    finite_sample_summary = {}
    for dataset in args.datasets:
        selected = [row for row in finite_sample_rows if row["dataset"] == dataset]
        if not selected:
            continue
        finite_sample_summary[dataset] = {
            "sample_size": args.calibration_sample_size,
            "eligible_categories": len(selected),
            "median_null_expected_fpr": float(
                np.median([row["finite_sample_null_expected_fpr_from_train_ecdf"] for row in selected])
            ),
            "macro_null_expected_fpr": float(
                np.mean([row["finite_sample_null_expected_fpr_from_train_ecdf"] for row in selected])
            ),
            "macro_null_median_fpr": float(
                np.mean([row["finite_sample_null_median_fpr_from_train_ecdf"] for row in selected])
            ),
            "macro_n_sample_median_test_fpr": float(
                np.mean([row["n200_median_test_fpr_over_subsample_thresholds"] for row in selected])
            ),
            "macro_n_sample_test_fpr": float(
                np.mean([row["n200_expected_test_fpr_over_subsample_thresholds"] for row in selected])
            ),
            "macro_full_train_q95_test_fpr": float(
                np.mean([row["full_train_q95_test_fpr"] for row in selected])
            ),
            "macro_test_excess_over_finite_sample_null": float(
                np.mean([row["test_excess_over_finite_sample_null"] for row in selected])
            ),
            "macro_median_test_excess_over_finite_sample_null": float(
                np.mean([row["test_median_excess_over_finite_sample_null"] for row in selected])
            ),
            "macro_test_excess_over_nominal": float(
                np.mean([row["test_excess_over_nominal_fpr"] for row in selected])
            ),
            "categories_full_train_q95_test_fpr_above_8_percent": sum(
                row["full_train_q95_test_fpr"] > 0.08 for row in selected
            ),
            "categories_with_q95_excess_binomial_bh_fdr_0_05": sum(
                row["test_fpr_at_train_q95_excess_significant_fdr_0_05"] for row in selected
            ),
        }
    (output_dir / "normal_shift_summary.json").write_text(
        json.dumps(
            {
                "datasets": dataset_summaries,
                "finite_sample_q95_null": finite_sample_summary,
                "interpretation": (
                    "Finite-sample null rates use the training-normal empirical distribution as the population, "
                    "repeatedly subsample calibration images without replacement, and compute expected exceedance "
                    "rates from the training ECDF. They isolate quantile-subsample error from train/test score shift."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved normal split audit under {output_dir}")
