"""LOCO centering with in-domain and cross-dataset industrial feature means."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .analysis import _cached_categories, _load_category_shards, _records_for_label, _threshold_for_macro_fpr


SCORE_FIELDS = {"global": "global_logits", "maxpool": "image_max_logits"}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _cache_category(cache_root: Path, dataset: str, category: str) -> dict:
    train_shards = _load_category_shards(cache_root, dataset, "train", category)
    test_shards = _load_category_shards(cache_root, dataset, "test", category)
    train = _records_for_label(train_shards, "train", 0)
    test = _records_for_label(test_shards, "test", 0)
    text_path = cache_root / dataset / "text_features" / f"{category}.pt"
    text = torch.load(text_path, map_location="cpu", weights_only=False)
    return {
        "train_features": train["global_features"].astype(np.float64),
        "train_scores": {
            "global": train["global_logits"].astype(np.float64),
            "maxpool": train["image_max_logits"].astype(np.float64),
        },
        "test_scores": {
            "global": test["global_logits"].astype(np.float64),
            "maxpool": test["image_max_logits"].astype(np.float64),
        },
        "delta_text": text["delta_text"].numpy().astype(np.float64),
        "n_train": int(train["global_logits"].size),
        "n_test": int(test["global_logits"].size),
    }


def _validate_run(cache_root: Path, dataset: str) -> dict:
    run = json.loads((cache_root / dataset / "run.json").read_text(encoding="utf-8"))
    if run.get("is_smoke", False):
        raise ValueError(f"{dataset} cache is a smoke run")
    model = run["model"]
    if model.get("physical_gpu") is None or int(model["physical_gpu"]) == 1:
        raise ValueError(f"{dataset} cache lacks valid GPU provenance or was computed on excluded GPU 1")
    return run


def _macro_feature_mean(categories: list[str], data: dict[str, dict]) -> np.ndarray:
    return np.stack([data[category]["train_features"].mean(axis=0) for category in categories]).mean(axis=0)


def _centered_scores(
    data: dict[str, dict],
    categories: list[str],
    prior_mean: np.ndarray,
    temperature: float,
    score_type: str,
    split: str,
) -> dict[str, np.ndarray]:
    score_key = "train_scores" if split == "train" else "test_scores"
    return {
        category: data[category][score_key][score_type]
        - float(prior_mean @ data[category]["delta_text"]) / temperature
        for category in categories
    }


def _run_loco(
    target_name: str,
    prior_name: str,
    target_categories: list[str],
    target_data: dict[str, dict],
    prior_by_fold: dict[str, np.ndarray],
    temperature: float,
) -> list[dict]:
    rows = []
    for score_type in SCORE_FIELDS:
        for heldout in target_categories:
            mean_feature = prior_by_fold[heldout]
            train_scores = _centered_scores(
                target_data, target_categories, mean_feature, temperature, score_type, "train"
            )
            test_scores = _centered_scores(
                target_data, target_categories, mean_feature, temperature, score_type, "test"
            )
            calibration = {category: scores for category, scores in train_scores.items() if category != heldout}
            threshold, calibration_fpr = _threshold_for_macro_fpr(calibration)
            heldout_train_fpr = float(np.mean(train_scores[heldout] > threshold))
            heldout_test_fpr = float(np.mean(test_scores[heldout] > threshold))
            raw_scores = target_data[heldout]["test_scores"][score_type]
            raw_threshold, raw_calibration_fpr = _threshold_for_macro_fpr(
                {
                    category: target_data[category]["train_scores"][score_type]
                    for category in target_categories if category != heldout
                }
            )
            raw_test_fpr = float(np.mean(raw_scores > raw_threshold))
            raw_train_scores = target_data[heldout]["train_scores"][score_type]
            raw_train_fpr = float(np.mean(raw_train_scores > raw_threshold))
            rows.append(
                {
                    "target_dataset": target_name,
                    "prior_source": prior_name,
                    "score_type": score_type,
                    "heldout_category": heldout,
                    "n_heldout_test_normal": target_data[heldout]["n_test"],
                    "prior_mean_norm": float(np.linalg.norm(mean_feature)),
                    "centered_threshold_logit": threshold,
                    "centered_calibration_macro_fpr": calibration_fpr,
                    "centered_heldout_train_fpr": heldout_train_fpr,
                    "centered_heldout_test_fpr": heldout_test_fpr,
                    "raw_threshold_logit": raw_threshold,
                    "raw_calibration_macro_fpr": raw_calibration_fpr,
                    "raw_heldout_train_fpr": raw_train_fpr,
                    "raw_heldout_test_fpr": raw_test_fpr,
                    "heldout_train_fpr_change": heldout_train_fpr - raw_train_fpr,
                    "heldout_test_fpr_change": heldout_test_fpr - raw_test_fpr,
                }
            )
    return rows


def _summarize_rows(rows: list[dict]) -> list[dict]:
    summaries = []
    grouped = {}
    for row in rows:
        key = (row["target_dataset"], row["prior_source"], row["score_type"])
        grouped.setdefault(key, []).append(row)
    for (target, source, score_type), values in grouped.items():
        raw_train = np.asarray([row["raw_heldout_train_fpr"] for row in values])
        centered_train = np.asarray([row["centered_heldout_train_fpr"] for row in values])
        raw_test = np.asarray([row["raw_heldout_test_fpr"] for row in values])
        centered_test = np.asarray([row["centered_heldout_test_fpr"] for row in values])
        summaries.append(
            {
                "target_dataset": target,
                "prior_source": source,
                "score_type": score_type,
                "category_count": len(values),
                "raw_loco_train_fpr_min": float(raw_train.min()),
                "raw_loco_train_fpr_max": float(raw_train.max()),
                "raw_loco_train_fpr_variance": float(raw_train.var()),
                "centered_loco_train_fpr_min": float(centered_train.min()),
                "centered_loco_train_fpr_max": float(centered_train.max()),
                "centered_loco_train_fpr_variance": float(centered_train.var()),
                "worst_train_fpr_change": float(centered_train.max() - raw_train.max()),
                "macro_train_fpr_change": float(centered_train.mean() - raw_train.mean()),
                "raw_loco_test_fpr_min": float(raw_test.min()),
                "raw_loco_test_fpr_max": float(raw_test.max()),
                "centered_loco_test_fpr_min": float(centered_test.min()),
                "centered_loco_test_fpr_max": float(centered_test.max()),
                "worst_test_fpr_change": float(centered_test.max() - raw_test.max()),
                "macro_test_fpr_change": float(centered_test.mean() - raw_test.mean()),
            }
        )
    return summaries


def run_industrial_prior_analysis(args) -> None:
    cache_root = Path(args.cache).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = {dataset: _validate_run(cache_root, dataset) for dataset in args.datasets}
    reference = run_metadata[args.datasets[0]]["model"]
    for dataset, run in run_metadata.items():
        model = run["model"]
        if model["weight_sha256"] != reference["weight_sha256"] or model["backbone"] != reference["backbone"]:
            raise ValueError("Industrial source and target caches must use the same backbone checkpoint")

    data_by_dataset = {}
    categories_by_dataset = {}
    temperature_by_dataset = {}
    for dataset in args.datasets:
        categories = sorted(_cached_categories(cache_root, dataset, "train") & _cached_categories(cache_root, dataset, "test"))
        data_by_dataset[dataset] = {
            category: _cache_category(cache_root, dataset, category)
            for category in categories
        }
        categories_by_dataset[dataset] = categories
        temperature_by_dataset[dataset] = float(run_metadata[dataset]["model"]["temperature"])

    rows = []
    for dataset in args.datasets:
        categories = categories_by_dataset[dataset]
        data = data_by_dataset[dataset]
        temperature = temperature_by_dataset[dataset]
        loco_means = {
            heldout: _macro_feature_mean(
                [category for category in categories if category != heldout], data
            )
            for heldout in categories
        }
        rows.extend(_run_loco(dataset, "within_dataset_macro_mean_loco", categories, data, loco_means, temperature))

    if "mvtec" in data_by_dataset and "visa" in data_by_dataset:
        for source, target in (("visa", "mvtec"), ("mvtec", "visa")):
            source_mean = _macro_feature_mean(categories_by_dataset[source], data_by_dataset[source])
            target = target
            prior_by_fold = {category: source_mean for category in categories_by_dataset[target]}
            rows.extend(
                _run_loco(
                    target,
                    f"{source}_macro_mean_cross_dataset",
                    categories_by_dataset[target],
                    data_by_dataset[target],
                    prior_by_fold,
                    temperature_by_dataset[target],
                )
            )

    summaries = _summarize_rows(rows)
    imagenet_path = Path(args.imagenet_stage1).expanduser().resolve()
    if imagenet_path.is_file():
        imagenet_summaries = json.loads(imagenet_path.read_text(encoding="utf-8"))
        imagenet_fpr_by_dataset: dict[str, list[dict]] = {}
        for dataset in args.datasets:
            fpr_path = imagenet_path.parent / f"{dataset}_loco_fpr.csv"
            if fpr_path.is_file():
                with fpr_path.open(newline="", encoding="utf-8") as stream:
                    imagenet_fpr_by_dataset[dataset] = list(csv.DictReader(stream))
        for dataset in args.datasets:
            for score_type in SCORE_FIELDS:
                imagenet_rows = [row for row in imagenet_summaries if row["dataset"] == dataset]
                if not imagenet_rows:
                    continue
                imagenet_row = imagenet_rows[0]
                score_key = "global" if score_type == "global" else "maxpool"
                imagenet_score = f"{score_key}_prior_centered"
                imagenet_values = [
                    float(row["heldout_fpr"])
                    for row in imagenet_fpr_by_dataset.get(dataset, [])
                    if row["score_type"] == imagenet_score
                ]
                matching = [row for row in summaries if row["target_dataset"] == dataset and row["score_type"] == score_type]
                for row in matching:
                    row["imagenet_centered_loco_train_fpr_min"] = float(min(imagenet_values)) if imagenet_values else None
                    row["imagenet_centered_loco_train_fpr_max"] = float(max(imagenet_values)) if imagenet_values else None
                    row["imagenet_centered_loco_train_fpr_variance"] = float(np.var(imagenet_values)) if imagenet_values else None

    _write_csv(output_dir / "industrial_prior_loco_fpr.csv", rows)
    (output_dir / "industrial_prior_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    for summary in summaries:
        print(
            f"{summary['target_dataset']} / {summary['prior_source']} / {summary['score_type']}: "
            f"train raw max={summary['raw_loco_train_fpr_max']:.3f}, "
            f"industrial centered max={summary['centered_loco_train_fpr_max']:.3f}, "
            f"worst train change={summary['worst_train_fpr_change']:+.3f}; "
            f"test max raw/centered={summary['raw_loco_test_fpr_max']:.3f}/"
            f"{summary['centered_loco_test_fpr_max']:.3f}"
        )
    print(f"Saved industrial-prior LOCO results under {output_dir}")
