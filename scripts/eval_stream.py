"""Evaluate causal feature-stream baselines on Real-IAD flow A."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cnsr_net_post.baselines import (  # noqa: E402
    BASELINE_CLASSES,
    CausalTPA,
    FeatureEMA,
    FramewiseIN,
    OfflineOracle,
    Static,
)
from cnsr_net_post.eval_stream import (  # noqa: E402
    BaseStreamingAD,
    StreamEvaluation,
    StreamFrame,
    evaluate_stream,
    prediction_journal,
    write_frame_log,
)


DEFAULT_STREAM_ROOT = PROJECT_ROOT / "artifacts/realiad_fewshot_stream_v1"
DEFAULT_FEATURE_ROOT = DEFAULT_STREAM_ROOT / "dinov2_patch_features_fp16"
DEFAULT_REFERENCE_ROOT = DEFAULT_FEATURE_ROOT / "references"
DEFAULT_OUTPUT = PROJECT_ROOT / "results/stream_A"
DEFAULT_CATEGORIES = ["pcb", "button_battery", "mint", "zipper", "toothbrush"]
DEFAULT_SEEDS = [2026, 2027, 2028]
METHOD_ORDER = [*BASELINE_CLASSES, "OfflineOracle"]
SUMMARY_FIELDS = [
    "method",
    "category",
    "seed",
    "tau_0",
    "overall_auroc",
    "chunk_auroc_mean",
    "chunk_auroc_min",
    "overall_fpr",
    "max_chunk_fpr",
    "update_ms",
    "frame_count",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def _torch_features(array: np.ndarray, row: int, device: torch.device) -> torch.Tensor:
    values = torch.from_numpy(np.array(array[row], dtype=np.float16, copy=True))
    return values.to(device=device, dtype=torch.float32, non_blocking=False)


class ReferenceFeatureStore:
    def __init__(self, feature_root: Path) -> None:
        index_path = feature_root / "reference_feature_index.csv"
        self.index = {
            (row["category"], row["image_path"]): int(row["row_in_array"])
            for row in _read_csv(index_path)
        }
        self.arrays: dict[str, np.ndarray] = {}
        for category in {key[0] for key in self.index}:
            self.arrays[category] = np.load(feature_root / f"{category}.npy", mmap_mode="r", allow_pickle=False)

    def get(self, row: dict[str, str], device: torch.device) -> torch.Tensor:
        key = (row["category"], row["image_path"])
        if key not in self.index:
            raise KeyError(f"No cached P0/Calib feature for {key}")
        return _torch_features(self.arrays[key[0]], self.index[key], device)


class StreamFeatureStore:
    def __init__(self, feature_root: Path) -> None:
        self.feature_root = feature_root
        self.shards: dict[tuple[str, str], np.ndarray] = {}

    def get(self, row: dict[str, str], device: torch.device) -> torch.Tensor:
        key = (row["category"], row["feature_shard"])
        if key not in self.shards:
            path = self.feature_root / row["feature_shard"]
            self.shards[key] = np.load(path, mmap_mode="r", allow_pickle=False)
        return _torch_features(self.shards[key], int(row["row_in_shard"]), device)


def _physical_gpu_index(device_name: str, declared_physical_gpu: int | None) -> int | None:
    if not device_name.startswith("cuda"):
        return None
    logical_index = int(device_name.split(":", 1)[1]) if ":" in device_name else 0
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible_devices:
        visible_ids = [value.strip() for value in visible_devices.split(",")]
        if logical_index >= len(visible_ids):
            raise ValueError(f"{device_name} is outside CUDA_VISIBLE_DEVICES={visible_devices}")
        visible_id = visible_ids[logical_index]
        if visible_id.isdigit():
            physical_gpu = int(visible_id)
        else:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
            )
            uuid_to_index = {
                fields[1].strip(): int(fields[0].strip())
                for line in result.stdout.splitlines()
                if len(fields := line.split(",", 1)) == 2
            }
            if visible_id not in uuid_to_index:
                raise ValueError(f"Cannot map visible CUDA device {visible_id} to a physical GPU")
            physical_gpu = uuid_to_index[visible_id]
    else:
        physical_gpu = logical_index
    if declared_physical_gpu is not None and declared_physical_gpu != physical_gpu:
        raise ValueError(
            f"Declared physical GPU {declared_physical_gpu} does not match selected physical GPU {physical_gpu}"
        )
    if physical_gpu == 1:
        raise ValueError("Physical GPU 1 is excluded from this experiment")
    return physical_gpu


def _load_reference_rows(path: Path, category: str, seed: int) -> list[dict[str, str]]:
    return [
        row
        for row in _read_csv(path)
        if row["category"] == category and int(row["seed"]) == seed
    ]


def _oracle_features(
    rows: list[dict[str, str]],
    store: StreamFeatureStore,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    normals_by_view: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if int(row["label"]) == 0:
            normals_by_view[row["view"]].append(row)
    rng = np.random.default_rng(seed)
    selected: list[dict[str, str]] = []
    for view in sorted({f"C{i}" for i in range(1, 6)}):
        view_rows = sorted(normals_by_view[view], key=lambda row: int(row["frame_index"]))
        if len(view_rows) < 4:
            raise ValueError(f"OfflineOracle needs four normal frames for {view}, found {len(view_rows)}")
        chosen_indices = rng.choice(len(view_rows), size=4, replace=False)
        selected.extend(view_rows[int(index)] for index in chosen_indices)
    return torch.stack([store.get(row, device) for row in selected])


def _frame_iterator(
    rows: list[dict[str, str]],
    store: StreamFeatureStore,
    device: torch.device,
    max_frames: int | None,
):
    selected_rows = rows[:max_frames] if max_frames is not None else rows
    for row in selected_rows:
        yield StreamFrame(
            frame_id=int(row["frame_index"]),
            label=int(row["label"]),
            features=store.get(row, device),
        )


def _build_model(method: str, oracle_feats: torch.Tensor | None) -> BaseStreamingAD:
    if method == "OfflineOracle":
        if oracle_feats is None:
            raise ValueError("OfflineOracle requires its stream-derived reference features")
        model: BaseStreamingAD = OfflineOracle(oracle_feats)
    else:
        model_type = BASELINE_CLASSES[method]
        if method == "FeatureEMA":
            model = FeatureEMA(alpha=0.05)
        else:
            model = model_type()
    return model


def _save_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _mean_std(values: list[float]) -> str:
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        return "nan ± nan"
    mean = statistics.mean(finite_values)
    std = statistics.stdev(finite_values) if len(finite_values) > 1 else 0.0
    return f"{mean:.3f} ± {std:.3f}"


def _print_seed_summary(rows: list[dict[str, Any]], categories: list[str]) -> None:
    columns = [
        ("overall_auroc", "AUROC"),
        ("chunk_auroc_mean", "Chunk AUC μ"),
        ("chunk_auroc_min", "Chunk AUC min"),
        ("overall_fpr", "FPR"),
        ("max_chunk_fpr", "Max chunk FPR"),
        ("update_ms", "Update ms"),
    ]
    print("\nMean ± sample SD across seeds")
    print("Method | Category | " + " | ".join(title for _, title in columns))
    for method in METHOD_ORDER:
        for category in categories:
            group = [row for row in rows if row["method"] == method and row["category"] == category]
            if not group:
                continue
            metrics = [
                _mean_std([float(row[key]) for row in group])
                for key, _ in columns
            ]
            print(f"{method} | {category} | " + " | ".join(metrics))


def run_evaluation(args: argparse.Namespace) -> None:
    physical_gpu = _physical_gpu_index(args.device, args.physical_gpu)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    stream_root = args.stream_root.resolve()
    feature_root = args.feature_root.resolve()
    reference_root = args.reference_root.resolve()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_store = ReferenceFeatureStore(reference_root)
    stream_store = StreamFeatureStore(feature_root)
    feature_manifest = json.loads((feature_root / "manifest.json").read_text(encoding="utf-8"))
    reference_manifest = json.loads((reference_root / "manifest.json").read_text(encoding="utf-8"))
    if feature_manifest.get("feature_shape_per_image") != reference_manifest.get("feature_shape_per_image"):
        raise ValueError("Stream and reference feature shapes do not match")
    if feature_manifest.get("model_name") != reference_manifest.get("model_name"):
        raise ValueError("Stream and reference features were extracted with different encoders")
    if feature_manifest.get("checkpoint_sha256") != reference_manifest.get("checkpoint_sha256"):
        raise ValueError("Stream and reference features were extracted from different checkpoints")
    prototype_path = stream_root / "prototype_reference.csv"
    calibration_path = stream_root / "cold_start_calibration.csv"
    sequence_path = stream_root / "sequences.csv"
    sequence_rows = _read_csv(sequence_path)
    sequence_feature_rows = _read_csv(feature_root / "sequence_feature_index.csv")
    feature_locations = {
        (int(row["seed"]), row["category"], int(row["frame_index"])): row
        for row in sequence_feature_rows
    }
    for row in sequence_rows:
        feature_key = (int(row["seed"]), row["category"], int(row["frame_index"]))
        if feature_key not in feature_locations:
            raise KeyError(f"No cached stream feature location for {feature_key}")
        row.update(feature_locations[feature_key])

    requested_methods = args.methods or METHOD_ORDER
    for method in requested_methods:
        if method not in METHOD_ORDER:
            raise ValueError(f"Unknown method: {method}")
    methods = [method for method in METHOD_ORDER if method in requested_methods]
    run_config = {
        "flow": "A",
        "categories": args.categories,
        "seeds": args.seeds,
        "methods": methods,
        "top_k_patch_aggregation": 10,
        "feature_shape_per_image": feature_manifest["feature_shape_per_image"],
        "patch_count": feature_manifest["feature_shape_per_image"][0],
        "embedding_dim": feature_manifest["feature_shape_per_image"][1],
        "calibration_quantile": 0.95,
        "calibration_rule": "nearest-rank ceil(0.95*n), strict score > threshold",
        "update_order": "predict, record score/prediction, update, synchronize for update timing",
        "chunk_size": 200,
        "max_frames_per_stream": args.max_frames,
        "stream_index": str(sequence_path),
        "feature_root": str(feature_root),
        "reference_root": str(reference_root),
        "device": args.device,
        "physical_gpu": physical_gpu,
    }
    if any(m in ("OursV2-Affine", "OursV2-Cluster") for m in methods):
        run_config["ours_v2"] = dict(gamma=args.ours_v2_gamma, ridge=0.03, rank_or_clusters=32,
                                     direction="P0 -> stream", seed="sequence seed")
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    results: list[dict[str, Any]] = []
    for category in args.categories:
        for seed in args.seeds:
            frames = sorted(
                (
                    row
                    for row in sequence_rows
                    if row["category"] == category and int(row["seed"]) == seed
                ),
                key=lambda row: int(row["frame_index"]),
            )
            if len(frames) != 1200 and args.max_frames is None:
                raise ValueError(f"Expected 1200 frames for {category}, seed {seed}, found {len(frames)}")
            if [int(row["frame_index"]) for row in frames] != list(range(len(frames))):
                raise ValueError(f"Frame indices are not contiguous for {category}, seed {seed}")
            prototype_rows = _load_reference_rows(prototype_path, category, seed)
            calibration_rows = _load_reference_rows(calibration_path, category, seed)
            if len(prototype_rows) != 4 or len(calibration_rows) != 20:
                raise ValueError(
                    f"Expected four P0 and twenty Calib images for {category}, seed {seed}, "
                    f"found {len(prototype_rows)} and {len(calibration_rows)}"
                )
            prototype_views = {row["view"] for row in prototype_rows}
            calibration_views = Counter(row["view"] for row in calibration_rows)
            if len(prototype_views) != 4:
                raise ValueError(f"P0 must contain four distinct views for {category}, seed {seed}")
            if calibration_views != Counter({f"C{index}": 4 for index in range(1, 6)}):
                raise ValueError(f"Calib must contain four images from each C1-C5 view for {category}, seed {seed}")
            labels = Counter(int(row["label"]) for row in frames)
            if labels != Counter({0: 1140, 1: 60}) and args.max_frames is None:
                raise ValueError(
                    f"Expected 1140 normal and 60 defect frames for {category}, seed {seed}, found {labels}"
                )
            p0_feats = torch.stack([reference_store.get(row, device) for row in prototype_rows])
            calibration_feats = [reference_store.get(row, device) for row in calibration_rows]
            for method in methods:
                oracle_feats = (
                    _oracle_features(frames, stream_store, device, seed)
                    if method == "OfflineOracle"
                    else None
                )
                if method in ("OursV2-Affine", "OursV2-Cluster"):
                    model = BASELINE_CLASSES[method](gamma=args.ours_v2_gamma, seed=seed)
                else:
                    model = _build_model(method, oracle_feats if method == "OfflineOracle" else None)
                log_dir = output_dir / "logs"
                log_path = log_dir / f"{method}__{category}__seed{seed}.csv"
                journal = prediction_journal(log_path) if method in ("OursV1", "OursV2-Affine", "OursV2-Cluster") else nullcontext(None)
                with journal as record_prediction:
                    evaluation: StreamEvaluation = evaluate_stream(
                        model=model, p0_feats=p0_feats, calibration_feats=calibration_feats,
                        stream=_frame_iterator(frames, stream_store, device, args.max_frames),
                        device=device, chunk_size=200, quantile=0.95, record_prediction=record_prediction,
                    )
                write_frame_log(log_path, evaluation.frame_rows)
                result = {
                    "method": method,
                    "category": category,
                    "seed": seed,
                    "tau_0": evaluation.tau_0,
                    **evaluation.metrics,
                }
                results.append(result)
                _save_summary(output_dir / "summary.csv", results)
                print(
                    f"{method:12s} {category:14s} seed={seed} "
                    f"AUROC={evaluation.metrics['overall_auroc']:.4f} "
                    f"FPR={evaluation.metrics['overall_fpr']:.4f} "
                    f"update={evaluation.metrics['update_ms']:.3f} ms",
                    flush=True,
                )

    _print_seed_summary(results, args.categories)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-root", type=Path, default=DEFAULT_STREAM_ROOT)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--methods", nargs="+", choices=METHOD_ORDER)
    parser.add_argument("--ours-v2-gamma", type=float, default=0.95)
    parser.add_argument("--max-frames", type=int, help="Debug option to evaluate only the first frames")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu", type=int)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be positive")
    run_evaluation(args)


if __name__ == "__main__":
    main()
