"""Quantify how many normal images stabilize class-specific upper-tail estimates."""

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

from .analysis import _cached_categories, _load_category_shards, _records_for_label


QUANTILES = {"q95": 0.95, "q99": 0.99}
SCORE_FIELDS = {"global": "global_logits", "maxpool": "image_max_logits"}
MAX_ACCEPTABLE_THRESHOLD_ERROR_SD = 0.25
ACCEPTABLE_TEST_FPR = {"q95": (0.03, 0.08), "q99": (0.00, 0.02)}
WILSON_Z_95 = 1.959963984540054


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sample_sizes(requested: list[int], available: int) -> list[int]:
    return sorted({size for size in requested if 1 <= size <= available})


def _wilson_interval(successes: np.ndarray, trials: int) -> tuple[np.ndarray, np.ndarray]:
    rates = successes / trials
    z_squared = WILSON_Z_95**2
    denominator = 1.0 + z_squared / trials
    center = (rates + z_squared / (2.0 * trials)) / denominator
    margin = (
        WILSON_Z_95
        * np.sqrt(rates * (1.0 - rates) / trials + z_squared / (4.0 * trials**2))
        / denominator
    )
    return np.maximum(0.0, center - margin), np.minimum(1.0, center + margin)


def _category_curves(
    dataset: str,
    category: str,
    score_type: str,
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    sample_sizes: list[int],
    bootstrap: int,
    rng: np.random.Generator,
    base_sample_sizes: list[int] | None = None,
) -> list[dict]:
    if train_scores.size < 2:
        raise ValueError(f"Need at least two training-normal scores for {dataset}/{category}")
    if test_scores.size == 0:
        raise ValueError(f"No independent test-normal scores for {dataset}/{category}")

    sample_sizes = _sample_sizes(sample_sizes, train_scores.size)
    base_sample_sizes = sample_sizes if base_sample_sizes is None else base_sample_sizes
    full_std = float(np.std(train_scores, ddof=1))
    full_reference = {name: float(np.quantile(train_scores, quantile)) for name, quantile in QUANTILES.items()}
    permutations = np.argsort(rng.random((bootstrap, train_scores.size)), axis=1)
    rows = []
    for size in sample_sizes:
        sampled_scores = train_scores[permutations[:, :size]]
        draws = {name: np.quantile(sampled_scores, quantile, axis=1) for name, quantile in QUANTILES.items()}
        test_fprs = {
            name: np.mean(test_scores[None, :] > thresholds[:, None], axis=1)
            for name, thresholds in draws.items()
        }
        test_fpr_intervals = {}
        for name, thresholds in draws.items():
            false_positives = np.sum(test_scores[None, :] > thresholds[:, None], axis=1)
            interval_lower, interval_upper = _wilson_interval(false_positives, test_scores.size)
            test_fpr_intervals[name] = (
                float(np.quantile(interval_lower, 0.025)),
                float(np.quantile(interval_upper, 0.975)),
            )

        for name, quantile in QUANTILES.items():
            signed_errors = draws[name] - full_reference[name]
            absolute_errors = np.abs(signed_errors)
            signed_errors_sd = signed_errors / full_std if full_std > 0 else np.full_like(signed_errors, np.nan)
            absolute_errors_sd = absolute_errors / full_std if full_std > 0 else np.full_like(absolute_errors, np.nan)
            fpr_low, fpr_high = ACCEPTABLE_TEST_FPR[name]
            test_fpr_low, test_fpr_high = (float(value) for value in test_fpr_intervals[name])
            rows.append(
                {
                    "dataset": dataset,
                    "category": category,
                    "score_type": score_type,
                    "quantile": name,
                    "sample_size": size,
                    "is_base_sample_size": bool(size in base_sample_sizes),
                    "available_train_normals": int(train_scores.size),
                    "is_full_reference_sample_size": bool(size == train_scores.size),
                    "test_normals": int(test_scores.size),
                    "full_train_reference_logit": full_reference[name],
                    "median_estimated_threshold_logit": float(np.median(draws[name])),
                    "median_signed_error_logit": float(np.median(signed_errors)),
                    "median_absolute_error_logit": float(np.median(absolute_errors)),
                    "p90_absolute_error_logit": float(np.quantile(absolute_errors, 0.90)),
                    "p95_absolute_error_logit": float(np.quantile(absolute_errors, 0.95)),
                    "p10_signed_error_in_train_sd": float(np.quantile(signed_errors_sd, 0.10)),
                    "median_signed_error_in_train_sd": float(np.median(signed_errors_sd)),
                    "p90_signed_error_in_train_sd": float(np.quantile(signed_errors_sd, 0.90)),
                    "median_absolute_error_in_train_sd": (
                        float(np.median(absolute_errors_sd)) if full_std > 0 else float("nan")
                    ),
                    "p90_absolute_error_in_train_sd": (
                        float(np.quantile(absolute_errors_sd, 0.90))
                        if full_std > 0 else float("nan")
                    ),
                    "p95_absolute_error_in_train_sd": (
                        float(np.quantile(absolute_errors_sd, 0.95))
                        if full_std > 0 else float("nan")
                    ),
                    "threshold_error_tolerance_in_train_sd": MAX_ACCEPTABLE_THRESHOLD_ERROR_SD,
                    "threshold_error_criterion_met": bool(
                        full_std > 0
                        and np.quantile(absolute_errors_sd, 0.90) <= MAX_ACCEPTABLE_THRESHOLD_ERROR_SD
                    ),
                    "median_independent_test_fpr": float(np.median(test_fprs[name])),
                    "p90_independent_test_fpr": float(np.quantile(test_fprs[name], 0.90)),
                    "independent_test_fpr_ci95_lower": test_fpr_low,
                    "independent_test_fpr_ci95_upper": test_fpr_high,
                    "target_fpr": 1.0 - quantile,
                    "acceptable_test_fpr_min": fpr_low,
                    "acceptable_test_fpr_max": fpr_high,
                    "test_fpr_point_within_range": bool(
                        fpr_low <= np.median(test_fprs[name]) <= fpr_high
                    ),
                    "test_fpr_ci95_within_range": bool(test_fpr_low >= fpr_low and test_fpr_high <= fpr_high),
                    "bootstrap_replicates": bootstrap,
                    "test_fpr_interval_method": "95% Wilson intervals across test normals, enveloped over training-subset thresholds",
                }
            )
    return rows


def _plot_error_curves(dataset: str, rows: list[dict], output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.0, 5.0))
    colors = {"q95": "#315a7d", "q99": "#df7a35"}
    styles = {"global": "-", "maxpool": "--"}
    for quantile in QUANTILES:
        for score_type in SCORE_FIELDS:
            selected = [
                row for row in rows
                if row["quantile"] == quantile and row["score_type"] == score_type
                and row["is_base_sample_size"]
            ]
            sizes = sorted({int(row["sample_size"]) for row in selected})
            medians = []
            high = []
            low = []
            for size in sizes:
                category_rows = [
                    row for row in selected
                    if int(row["sample_size"]) == size and not row["is_full_reference_sample_size"]
                ]
                medians.append(float(np.median([row["median_absolute_error_in_train_sd"] for row in category_rows])))
                high.append(float(np.quantile([row["p90_absolute_error_in_train_sd"] for row in category_rows], 0.90)))
                low.append(float(np.quantile([row["median_absolute_error_in_train_sd"] for row in category_rows], 0.10)))
            axis.plot(
                sizes,
                medians,
                marker="o",
                linestyle=styles[score_type],
                color=colors[quantile],
                label=f"{score_type} {quantile} median error",
            )
            axis.fill_between(sizes, low, high, color=colors[quantile], alpha=0.09)
    axis.set_xscale("log")
    axis.set_xlabel("Normal training images used to estimate the quantile")
    axis.set_ylabel("Absolute threshold error (category training-score SD)")
    axis.axhline(MAX_ACCEPTABLE_THRESHOLD_ERROR_SD, color="#555555", linestyle=":", linewidth=1)
    axis.set_title(f"{dataset}: normal-sample size and tail-quantile stability")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_dir / f"{dataset}_sample_size_error.png", dpi=180)
    plt.close(figure)


def _plot_fpr_curves(dataset: str, rows: list[dict], output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.0, 5.0))
    colors = {"q95": "#315a7d", "q99": "#df7a35"}
    styles = {"global": "-", "maxpool": "--"}
    for quantile in QUANTILES:
        for score_type in SCORE_FIELDS:
            selected = [
                row for row in rows
                if row["quantile"] == quantile and row["score_type"] == score_type
                and row["is_base_sample_size"]
            ]
            sizes = sorted({int(row["sample_size"]) for row in selected})
            medians = []
            lower = []
            upper = []
            for size in sizes:
                category_rows = [row for row in selected if int(row["sample_size"]) == size]
                medians.append(float(np.median([row["median_independent_test_fpr"] for row in category_rows])))
                lower.append(float(np.quantile([row["independent_test_fpr_ci95_lower"] for row in category_rows], 0.10)))
                upper.append(float(np.quantile([row["independent_test_fpr_ci95_upper"] for row in category_rows], 0.90)))
            axis.plot(
                sizes,
                medians,
                marker="o",
                linestyle=styles[score_type],
                color=colors[quantile],
                label=f"{score_type} {quantile} median FPR",
            )
            axis.fill_between(sizes, lower, upper, color=colors[quantile], alpha=0.08)
            fpr_low, fpr_high = ACCEPTABLE_TEST_FPR[quantile]
            axis.axhspan(fpr_low, fpr_high, color=colors[quantile], alpha=0.035)
            axis.axhline(1.0 - QUANTILES[quantile], color=colors[quantile], linestyle=":", linewidth=1)
    axis.set_xscale("log")
    axis.set_xlabel("Normal training images used to estimate the threshold")
    axis.set_ylabel("Independent test-normal false-positive rate")
    axis.set_title(f"{dataset}: test FPR after normal-quantile calibration")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_dir / f"{dataset}_sample_size_test_fpr.png", dpi=180)
    plt.close(figure)


def _summarize(
    dataset: str,
    rows: list[dict],
    cache_physical_gpu: int,
    sample_sizes: list[int],
) -> dict:
    categories = sorted({str(row["category"]) for row in rows})
    summary = {
        "dataset": dataset,
        "cache_physical_gpu": cache_physical_gpu,
        "total_categories": len(categories),
        "score_types": {},
    }
    for score_type in SCORE_FIELDS:
        summary["score_types"][score_type] = {"quantiles": {}}
        score_rows = [row for row in rows if row["score_type"] == score_type]
        for quantile in QUANTILES:
            selected = [row for row in score_rows if row["quantile"] == quantile]
            size_summary = []
            for size in sample_sizes:
                current = [row for row in selected if int(row["sample_size"]) == size]
                error_rows = [row for row in current if not row["is_full_reference_sample_size"]]
                category_error = [float(row["median_absolute_error_in_train_sd"]) for row in error_rows]
                category_error_p90 = [float(row["p90_absolute_error_in_train_sd"]) for row in error_rows]
                signed_error = [float(row["median_signed_error_in_train_sd"]) for row in error_rows]
                category_fpr = [float(row["median_independent_test_fpr"]) for row in current]
                category_fpr_ci_low = [float(row["independent_test_fpr_ci95_lower"]) for row in current]
                category_fpr_ci_high = [float(row["independent_test_fpr_ci95_upper"]) for row in current]
                error_coverage = sum(bool(row["threshold_error_criterion_met"]) for row in error_rows)
                fpr_point_coverage = sum(bool(row["test_fpr_point_within_range"]) for row in current)
                fpr_interval_coverage = sum(bool(row["test_fpr_ci95_within_range"]) for row in current)
                size_summary.append(
                    {
                        "sample_size": size,
                        "eligible_category_count": len(current),
                        "eligible_category_coverage": len(current) / len(categories),
                        "total_category_count": len(categories),
                        "subsampled_category_count_for_error_metrics": len(error_rows),
                        "full_reference_category_count": len(current) - len(error_rows),
                        "threshold_error_criterion": {
                            "p90_absolute_error_max_train_sd": MAX_ACCEPTABLE_THRESHOLD_ERROR_SD,
                            "categories_passing": error_coverage,
                            "passing_fraction_of_subsampled_categories": (
                                error_coverage / len(error_rows) if error_rows else None
                            ),
                            "passing_fraction_of_all_categories": error_coverage / len(categories),
                        },
                        "signed_error_in_train_sd_distribution_across_category_medians": {
                            "p10": float(np.quantile(signed_error, 0.10)) if signed_error else None,
                            "median": float(np.median(signed_error)) if signed_error else None,
                            "p90": float(np.quantile(signed_error, 0.90)) if signed_error else None,
                        },
                        "median_category_median_abs_error_in_train_sd": (
                            float(np.median(category_error)) if category_error else None
                        ),
                        "p90_category_median_abs_error_in_train_sd": (
                            float(np.quantile(category_error, 0.90)) if category_error else None
                        ),
                        "p90_category_p90_abs_error_in_train_sd": (
                            float(np.quantile(category_error_p90, 0.90)) if category_error_p90 else None
                        ),
                        "macro_mean_of_category_median_test_fpr": (
                            float(np.mean(category_fpr)) if category_fpr else None
                        ),
                        "category_q90_median_test_fpr": (
                            float(np.quantile(category_fpr, 0.90)) if category_fpr else None
                        ),
                        "median_category_test_fpr_ci95": {
                            "lower": float(np.median(category_fpr_ci_low)) if category_fpr_ci_low else None,
                            "upper": float(np.median(category_fpr_ci_high)) if category_fpr_ci_high else None,
                        },
                        "category_fpr_ci95_envelope_q10_q90": {
                            "lower_q10": (
                                float(np.quantile(category_fpr_ci_low, 0.10)) if category_fpr_ci_low else None
                            ),
                            "upper_q90": (
                                float(np.quantile(category_fpr_ci_high, 0.90)) if category_fpr_ci_high else None
                            ),
                        },
                        "acceptable_test_fpr_range": list(ACCEPTABLE_TEST_FPR[quantile]),
                        "categories_with_point_fpr_in_range": fpr_point_coverage,
                        "point_fpr_coverage_of_eligible_categories": (
                            fpr_point_coverage / len(current) if current else None
                        ),
                        "categories_with_full_ci95_in_range": fpr_interval_coverage,
                        "ci95_fpr_coverage_of_eligible_categories": (
                            fpr_interval_coverage / len(current) if current else None
                        ),
                    }
                )
            summary["score_types"][score_type]["quantiles"][quantile] = size_summary
    return summary


def _aggregate_rows(summaries: list[dict]) -> list[dict]:
    aggregate = []
    for dataset_summary in summaries:
        for score_type, score_summary in dataset_summary["score_types"].items():
            for quantile, sample_rows in score_summary["quantiles"].items():
                target_fpr = 1.0 - QUANTILES[quantile]
                fpr_low, fpr_high = ACCEPTABLE_TEST_FPR[quantile]
                for row in sample_rows:
                    error = row["threshold_error_criterion"]
                    median_ci = row["median_category_test_fpr_ci95"]
                    ci_envelope = row["category_fpr_ci95_envelope_q10_q90"]
                    signed_error = row["signed_error_in_train_sd_distribution_across_category_medians"]
                    aggregate.append(
                        {
                            "dataset": dataset_summary["dataset"],
                            "score_type": score_type,
                            "quantile": quantile,
                            "sample_size": row["sample_size"],
                            "eligible_category_count": row["eligible_category_count"],
                            "total_category_count": row["total_category_count"],
                            "eligible_category_coverage": row["eligible_category_coverage"],
                            "subsampled_category_count_for_error_metrics": row[
                                "subsampled_category_count_for_error_metrics"
                            ],
                            "full_reference_category_count": row["full_reference_category_count"],
                            "threshold_error_tolerance_in_train_sd": error[
                                "p90_absolute_error_max_train_sd"
                            ],
                            "categories_meeting_threshold_error": error["categories_passing"],
                            "threshold_error_pass_fraction_of_subsampled_categories": error[
                                "passing_fraction_of_subsampled_categories"
                            ],
                            "signed_error_p10_in_train_sd": signed_error["p10"],
                            "median_signed_error_in_train_sd": signed_error["median"],
                            "signed_error_p90_in_train_sd": signed_error["p90"],
                            "median_category_median_abs_error_in_train_sd": row[
                                "median_category_median_abs_error_in_train_sd"
                            ],
                            "p90_category_p90_abs_error_in_train_sd": row[
                                "p90_category_p90_abs_error_in_train_sd"
                            ],
                            "target_fpr": target_fpr,
                            "acceptable_test_fpr_min": fpr_low,
                            "acceptable_test_fpr_max": fpr_high,
                            "macro_mean_of_category_median_test_fpr": row[
                                "macro_mean_of_category_median_test_fpr"
                            ],
                            "category_q90_median_test_fpr": row["category_q90_median_test_fpr"],
                            "median_category_test_fpr_ci95_lower": median_ci["lower"],
                            "median_category_test_fpr_ci95_upper": median_ci["upper"],
                            "category_ci95_lower_q10": ci_envelope["lower_q10"],
                            "category_ci95_upper_q90": ci_envelope["upper_q90"],
                            "categories_with_point_fpr_in_range": row[
                                "categories_with_point_fpr_in_range"
                            ],
                            "point_fpr_coverage_of_eligible_categories": row[
                                "point_fpr_coverage_of_eligible_categories"
                            ],
                            "categories_with_full_ci95_in_range": row[
                                "categories_with_full_ci95_in_range"
                            ],
                            "ci95_fpr_coverage_of_eligible_categories": row[
                                "ci95_fpr_coverage_of_eligible_categories"
                            ],
                        }
                    )
    return aggregate


def _required_sample_size_rows(dataset: str, rows: list[dict]) -> list[dict]:
    required = []
    for score_type in SCORE_FIELDS:
        for quantile in QUANTILES:
            selected = [
                row for row in rows
                if row["score_type"] == score_type and row["quantile"] == quantile
            ]
            for category in sorted({str(row["category"]) for row in selected}):
                category_rows = sorted(
                    (row for row in selected if row["category"] == category),
                    key=lambda row: int(row["sample_size"]),
                )
                subreference_rows = [
                    row for row in category_rows if not row["is_full_reference_sample_size"]
                ]
                passing = [row for row in subreference_rows if row["threshold_error_criterion_met"]]
                reference_rows = [row for row in category_rows if row["is_full_reference_sample_size"]]
                required.append(
                    {
                        "dataset": dataset,
                        "category": category,
                        "score_type": score_type,
                        "quantile": quantile,
                        "threshold_error_tolerance_in_train_sd": MAX_ACCEPTABLE_THRESHOLD_ERROR_SD,
                        "required_calibration_normals": (
                            int(passing[0]["sample_size"])
                            if passing
                            else int(reference_rows[0]["sample_size"]) if reference_rows else None
                        ),
                        "first_subreference_sample_size_meeting_criterion": (
                            int(passing[0]["sample_size"]) if passing else None
                        ),
                        "criterion_met_at_tested_size": bool(passing or reference_rows),
                        "criterion_met_below_full_reference": bool(passing),
                        "criterion_met_only_at_full_reference": bool(not passing and reference_rows),
                        "full_reference_sample_size": (
                            int(reference_rows[0]["sample_size"]) if reference_rows else None
                        ),
                        "largest_tested_subreference_size": (
                            int(subreference_rows[-1]["sample_size"]) if subreference_rows else None
                        ),
                        "available_train_normals": int(category_rows[0]["available_train_normals"]),
                        "test_fpr_at_first_subreference_size_meeting_criterion": (
                            float(passing[0]["median_independent_test_fpr"]) if passing else None
                        ),
                        "test_fpr_ci95_lower_at_first_subreference_size_meeting_criterion": (
                            float(passing[0]["independent_test_fpr_ci95_lower"]) if passing else None
                        ),
                        "test_fpr_ci95_upper_at_first_subreference_size_meeting_criterion": (
                            float(passing[0]["independent_test_fpr_ci95_upper"]) if passing else None
                        ),
                        "test_fpr_ci95_within_range_at_first_subreference_size_meeting_criterion": (
                            bool(passing[0]["test_fpr_ci95_within_range"]) if passing else None
                        ),
                        "test_fpr_at_full_reference_sample_size": (
                            float(reference_rows[0]["median_independent_test_fpr"]) if reference_rows else None
                        ),
                        "test_fpr_ci95_lower_at_full_reference_sample_size": (
                            float(reference_rows[0]["independent_test_fpr_ci95_lower"]) if reference_rows else None
                        ),
                        "test_fpr_ci95_upper_at_full_reference_sample_size": (
                            float(reference_rows[0]["independent_test_fpr_ci95_upper"]) if reference_rows else None
                        ),
                    }
                )
    return required


def run_sample_size_analysis(args) -> None:
    cache_root = Path(args.cache).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_sizes = sorted(set(args.sample_sizes))
    if not requested_sizes or requested_sizes[0] < 1:
        raise ValueError("All sample sizes must be positive")
    if args.bootstrap < 1:
        raise ValueError("--bootstrap must be positive")

    summaries = []
    required_sample_sizes = []
    for dataset in args.datasets:
        run = json.loads((cache_root / dataset / "run.json").read_text(encoding="utf-8"))
        if run.get("is_smoke", False):
            raise ValueError(f"{dataset} feature cache is a smoke run, not a full dataset cache")
        physical_gpu = run["model"].get("physical_gpu")
        if physical_gpu is None or int(physical_gpu) == 1:
            raise ValueError(f"{dataset} cache lacks valid GPU provenance or used excluded GPU 1")
        categories = sorted(_cached_categories(cache_root, dataset, "train") & _cached_categories(cache_root, dataset, "test"))
        rng = np.random.default_rng(args.seed)
        dataset_rows = []
        for category in categories:
            train_shards = _load_category_shards(cache_root, dataset, "train", category)
            test_shards = _load_category_shards(cache_root, dataset, "test", category)
            train = _records_for_label(train_shards, "train", 0)
            test = _records_for_label(test_shards, "test", 0)
            category_sample_sizes = sorted(set(requested_sizes) | {int(train["global_logits"].size)})
            for score_type, field in SCORE_FIELDS.items():
                dataset_rows.extend(
                    _category_curves(
                        dataset,
                        category,
                        score_type,
                        train[field].astype(np.float64),
                        test[field].astype(np.float64),
                        category_sample_sizes,
                        args.bootstrap,
                        rng,
                        requested_sizes,
                    )
                )
        _write_csv(output_dir / f"{dataset}_sample_size.csv", dataset_rows)
        _plot_error_curves(dataset, dataset_rows, output_dir)
        _plot_fpr_curves(dataset, dataset_rows, output_dir)
        summaries.append(_summarize(dataset, dataset_rows, int(physical_gpu), requested_sizes))
        required_sample_sizes.extend(_required_sample_size_rows(dataset, dataset_rows))
        print(
            f"{dataset}: {len(categories)} categories, "
            f"sample sizes {min(int(row['sample_size']) for row in dataset_rows)}–"
            f"{max(int(row['sample_size']) for row in dataset_rows)} across available classes"
        )

    _write_csv(output_dir / "required_sample_sizes.csv", required_sample_sizes)
    _write_csv(output_dir / "sample_size_aggregate.csv", _aggregate_rows(summaries))
    result = {
        "protocol": {
            "nominal_fpr_targets": {name: 1.0 - quantile for name, quantile in QUANTILES.items()},
            "acceptable_test_fpr_ranges": ACCEPTABLE_TEST_FPR,
            "threshold_error_tolerance_in_train_sd": MAX_ACCEPTABLE_THRESHOLD_ERROR_SD,
            "threshold_error_criterion": "90th percentile absolute subsample quantile error <= tolerance",
            "test_fpr_interval_method": "95% Wilson intervals across test normals, enveloped over training-subset thresholds",
            "full_training_quantile_role": "empirical stability reference",
            "full_reference_rows_excluded_from_error_criterion_coverage": True,
        },
        "resampling": {
            "sample_sizes": requested_sizes,
            "bootstrap_replicates": args.bootstrap,
            "random_seed": args.seed,
            "analysis_execution": "CPU; cached score features only",
            "model_inference_gpu_used_in_this_analysis": None,
        },
        "datasets": summaries,
    }
    (output_dir / "sample_size_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved sample-size tables and figures under {output_dir}")
