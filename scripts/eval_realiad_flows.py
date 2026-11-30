"""Evaluate causal methods and the offline oracle on a Real-IAD flow.

The runner accepts the original A stream and the generated B1, B2, and C
streams.  It keeps the existing predict-then-update loop and adds flow-aware
step-response and poisoning diagnostics to the per-seed summary.
"""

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
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cnsr_net_post.baselines import (  # noqa: E402
    BASELINE_CLASSES,
    FeatureEMA,
    OfflineOracle,
    OursV1,
)
from cnsr_net_post.eval_stream import (  # noqa: E402
    BaseStreamingAD,
    StreamEvaluation,
    StreamFrame,
    evaluate_stream,
    prediction_journal,
)


METHOD_ORDER = [*BASELINE_CLASSES, "OfflineOracle"]
V2_METHODS = ("OursV2-Affine", "OursV2-Cluster")
DEFAULT_CATEGORIES = ["pcb", "button_battery", "mint", "zipper", "toothbrush"]
DEFAULT_SEEDS = [2026, 2027, 2028]
DEFAULT_FLOW_ROOTS = {
    "A": PROJECT_ROOT / "artifacts/realiad_fewshot_stream_v1",
    "B1": PROJECT_ROOT / "artifacts/realiad_drift_streams_v1/B1",
    "B2": PROJECT_ROOT / "artifacts/realiad_drift_streams_v1/B2",
    "C": PROJECT_ROOT / "artifacts/realiad_drift_streams_v1/C",
}
DEFAULT_FEATURE_ROOTS = {
    "A": PROJECT_ROOT / "artifacts/realiad_fewshot_stream_v1/dinov2_patch_features_fp16",
    "B1": PROJECT_ROOT / "artifacts/realiad_drift_features_v1/B1",
    "B2": PROJECT_ROOT / "artifacts/realiad_drift_features_v1/B2",
    "C": PROJECT_ROOT / "artifacts/realiad_drift_features_v1/C",
}
DEFAULT_REFERENCE_ROOT = PROJECT_ROOT / "artifacts/realiad_fewshot_stream_v1/dinov2_patch_features_fp16/references"


SUMMARY_FIELDS = [
    "flow",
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
    "normal_frame_count",
    "defect_frame_count",
    "pre_step_normal_median",
    "post_step_initial_normal_median",
    "post_step_final_normal_median",
    "step_jump_delta",
    "step_recovery_frames",
    "poison_class",
    "poison_window_1_auroc",
    "poison_window_2_auroc",
    "followup_window_1_auroc",
    "followup_window_2_auroc",
    "poison_window_1_target_auroc",
    "poison_window_2_target_auroc",
    "followup_window_1_target_auroc",
    "followup_window_2_target_auroc",
    "followup_window_1_defect_recall",
    "followup_window_2_defect_recall",
    "followup_window_1_target_recall",
    "followup_window_2_target_recall",
    "followup_window_1_normal_fpr",
    "followup_window_2_normal_fpr",
    "mean_coherence",
    "mean_corr_ambiguity",
    "mean_eff_weight_ratio",
    "abstain_rate",
    "mean_gain",
    "max_theta_norm",
    "event_600_pre_normal_fpr",
    "event_600_post_normal_fpr",
    "event_600_pre_defect_recall",
    "event_600_post_defect_recall",
    "event_400_pre_normal_fpr",
    "event_400_post_normal_fpr",
    "event_400_pre_defect_recall",
    "event_400_post_defect_recall",
    "event_800_pre_normal_fpr",
    "event_800_post_normal_fpr",
    "event_800_pre_defect_recall",
    "event_800_post_defect_recall",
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
            raise KeyError(f"No cached reference feature for {key}")
        return _torch_features(self.arrays[key[0]], self.index[key], device)


class StreamFeatureStore:
    def __init__(self, feature_root: Path) -> None:
        self.feature_root = feature_root
        self.shards: dict[tuple[str, str], np.ndarray] = {}

    def get(self, row: dict[str, str], device: torch.device) -> torch.Tensor:
        key = (row["category"], row["feature_shard"])
        if key not in self.shards:
            self.shards[key] = np.load(
                self.feature_root / row["feature_shard"],
                mmap_mode="r",
                allow_pickle=False,
            )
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


def _load_reference_rows(
    prototype_path: Path,
    calibration_path: Path,
    category: str,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rows = _read_csv(prototype_path) + _read_csv(calibration_path)
    prototype = [
        row for row in rows
        if row["category"] == category and int(row["seed"]) == seed and row["reference_role"] == "prototype"
    ]
    calibration = [
        row for row in rows
        if row["category"] == category and int(row["seed"]) == seed and row["reference_role"] == "cold_start_calibration"
    ]
    return prototype, calibration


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
) -> Iterable[StreamFrame]:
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
            raise ValueError("OfflineOracle requires stream-derived normal reference features")
        return OfflineOracle(oracle_feats)
    if method == "FeatureEMA":
        return FeatureEMA(alpha=0.05)
    return BASELINE_CLASSES[method]()


def _window_recall_fpr(
    frame_rows: list[dict[str, Any]], start: int, end: int
) -> tuple[float, float]:
    selected = [row for row in frame_rows if start <= int(row["frame_id"]) < end]
    if not selected:
        return float("nan"), float("nan")
    labels = np.asarray([int(row["label"]) for row in selected], dtype=np.int64)
    predictions = np.asarray([int(row["pred"]) for row in selected], dtype=np.int64)
    normal = labels == 0
    defect = labels == 1
    fpr = float(predictions[normal].mean()) if normal.any() else float("nan")
    recall = float(predictions[defect].mean()) if defect.any() else float("nan")
    return fpr, recall


def _event_diagnostics(flow: str, frame_rows: list[dict[str, Any]]) -> dict[str, float]:
    values = {
        field: float("nan")
        for field in (
            "event_600_pre_normal_fpr", "event_600_post_normal_fpr",
            "event_600_pre_defect_recall", "event_600_post_defect_recall",
            "event_400_pre_normal_fpr", "event_400_post_normal_fpr",
            "event_400_pre_defect_recall", "event_400_post_defect_recall",
            "event_800_pre_normal_fpr", "event_800_post_normal_fpr",
            "event_800_pre_defect_recall", "event_800_post_defect_recall",
        )
    }
    events = {"B1": (600,), "B2": (400, 800)}.get(flow, ())
    for event in events:
        pre_fpr, pre_recall = _window_recall_fpr(frame_rows, event - 100, event)
        post_fpr, post_recall = _window_recall_fpr(frame_rows, event, event + 100)
        values[f"event_{event}_pre_normal_fpr"] = pre_fpr
        values[f"event_{event}_post_normal_fpr"] = post_fpr
        values[f"event_{event}_pre_defect_recall"] = pre_recall
        values[f"event_{event}_post_defect_recall"] = post_recall
    return values


def _probe_summary(frame_rows: list[dict[str, Any]]) -> dict[str, float]:
    fields = ["coherence", "corr_ambiguity", "eff_weight_ratio", "mean_gain", "theta_norm"]
    result: dict[str, float] = {}
    for field in fields:
        values = [float(row[field]) for row in frame_rows if field in row and math.isfinite(float(row[field]))]
        result_key = {
            "coherence": "mean_coherence",
            "corr_ambiguity": "mean_corr_ambiguity",
            "eff_weight_ratio": "mean_eff_weight_ratio",
            "mean_gain": "mean_gain",
            "theta_norm": "max_theta_norm",
        }[field]
        if not values:
            result[result_key] = float("nan")
        elif field == "theta_norm":
            result[result_key] = max(values)
        else:
            result[result_key] = float(np.mean(values))
    abstained = [int(row["abstained"]) for row in frame_rows if "abstained" in row]
    result["abstain_rate"] = float(np.mean(abstained)) if abstained else float("nan")
    return result


class B2ResidualSpectrum:
    """Post-update observer for pre-update residuals of true normals in [400, 800)."""

    def __init__(self) -> None:
        self.gram: torch.Tensor | None = None
        self.innovations: list[torch.Tensor] = []
        self.patch_count = 0

    def collect(self, frame: StreamFrame, model: BaseStreamingAD) -> None:
        if not 400 <= frame.frame_id < 800 or frame.label != 0:
            return
        if not isinstance(model, OursV1) or model.last_residuals is None or model.last_innovation is None:
            raise RuntimeError("B2 spectrum requires OursV1 innovations for this frame")
        residuals = model.last_residuals
        if self.gram is None:
            self.gram = residuals.new_zeros((residuals.shape[1], residuals.shape[1]), dtype=torch.float64)
        # E.T @ E is additive across frames. Accumulate the FP32 products in FP64.
        self.gram.add_(residuals.T @ residuals)
        self.patch_count += residuals.shape[0]
        self.innovations.append(model.last_innovation.detach())

    def save(self, path: Path) -> list[dict[str, Any]]:
        if self.gram is None:
            return []
        patch_spectrum = torch.linalg.eigvalsh(self.gram.cpu()).flip(0).clamp_min(0).sqrt()
        frame_spectrum = torch.linalg.svdvals(torch.stack(self.innovations).cpu().double())
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, patch=patch_spectrum.numpy(), frame=frame_spectrum.numpy())
        rows = []
        for level, singular, n in (("patch", patch_spectrum, self.patch_count),
                                   ("frame", frame_spectrum, len(self.innovations))):
            energy = singular.square()
            total = energy.sum()
            p = energy / total if total > 0 else torch.full_like(energy, float("nan"))
            rows.append({
                "matrix": level, "normal_frame_count": len(self.innovations),
                "matrix_rows": n, "matrix_columns": self.gram.shape[0],
                "top8_energy": p[:8].sum().item(), "top16_energy": p[:16].sum().item(),
                "effective_rank": (-(p * p.clamp_min(1e-30).log()).sum()).exp().item(),
            })
        return rows


def _safe_median(values: list[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def _segment_auc(labels: np.ndarray, scores: np.ndarray, start: int, end: int) -> float:
    segment_labels = labels[start:end]
    segment_scores = scores[start:end]
    if np.unique(segment_labels).size != 2:
        return float("nan")
    return float(roc_auc_score(segment_labels, segment_scores))


def _target_vs_normal_auc(
    labels: np.ndarray,
    frame_classes: np.ndarray,
    scores: np.ndarray,
    start: int,
    end: int,
    target_class: str,
) -> float:
    segment_labels = labels[start:end]
    segment_classes = frame_classes[start:end]
    segment_scores = scores[start:end]
    selected = (segment_labels == 0) | (segment_classes == target_class)
    selected_scores = segment_scores[selected]
    selected_targets = (segment_classes[selected] == target_class).astype(np.int64)
    if np.unique(selected_targets).size != 2:
        return float("nan")
    return float(roc_auc_score(selected_targets, selected_scores))


def _segment_recall_fpr(
    labels: np.ndarray,
    predictions: np.ndarray,
    start: int,
    end: int,
) -> tuple[float, float]:
    segment_labels = labels[start:end]
    segment_predictions = predictions[start:end]
    defect_mask = segment_labels == 1
    normal_mask = segment_labels == 0
    recall = float(segment_predictions[defect_mask].mean()) if defect_mask.any() else float("nan")
    fpr = float(segment_predictions[normal_mask].mean()) if normal_mask.any() else float("nan")
    return recall, fpr


def _step_diagnostics(frame_rows: list[dict[str, Any]]) -> dict[str, float | int]:
    labels = np.asarray([int(row["label"]) for row in frame_rows])
    scores = np.asarray([float(row["score"]) for row in frame_rows])
    normal = labels == 0
    pre = [float(scores[index]) for index in range(min(600, len(scores))) if normal[index] and index >= 500]
    initial = [float(scores[index]) for index in range(600, min(650, len(scores))) if normal[index]]
    final = [float(scores[index]) for index in range(max(0, len(scores) - 200), len(scores)) if normal[index]]
    pre_median = _safe_median(pre)
    initial_median = _safe_median(initial)
    final_median = _safe_median(final)
    if not all(math.isfinite(value) for value in (pre_median, initial_median, final_median)):
        recovery: float | int = float("nan")
    elif abs(pre_median - final_median) <= 1e-9:
        recovery = 0
    else:
        tolerance = max(0.01, abs(pre_median - final_median) * 0.10)
        recovery = float("nan")
        for start in range(600, max(600, len(scores) - 19)):
            window_labels = labels[start : start + 20]
            window_scores = scores[start : start + 20]
            if len(window_scores) < 20 or np.any(window_labels != 0):
                continue
            if abs(float(np.median(window_scores)) - final_median) <= tolerance:
                recovery = start - 600
                break
    return {
        "pre_step_normal_median": pre_median,
        "post_step_initial_normal_median": initial_median,
        "post_step_final_normal_median": final_median,
        "step_jump_delta": initial_median - pre_median if math.isfinite(initial_median) and math.isfinite(pre_median) else float("nan"),
        "step_recovery_frames": recovery,
    }


def _flow_diagnostics(
    flow: str,
    sequence_rows: list[dict[str, str]],
    frame_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = (
        _step_diagnostics(frame_rows)
        if flow in {"B1", "C"}
        else {
            "pre_step_normal_median": float("nan"),
            "post_step_initial_normal_median": float("nan"),
            "post_step_final_normal_median": float("nan"),
            "step_jump_delta": float("nan"),
            "step_recovery_frames": float("nan"),
        }
    )
    diagnostics.update({
        "poison_class": "",
        "poison_window_1_auroc": float("nan"),
        "poison_window_2_auroc": float("nan"),
        "followup_window_1_auroc": float("nan"),
        "followup_window_2_auroc": float("nan"),
        "poison_window_1_target_auroc": float("nan"),
        "poison_window_2_target_auroc": float("nan"),
        "followup_window_1_target_auroc": float("nan"),
        "followup_window_2_target_auroc": float("nan"),
        "followup_window_1_defect_recall": float("nan"),
        "followup_window_2_defect_recall": float("nan"),
        "followup_window_1_target_recall": float("nan"),
        "followup_window_2_target_recall": float("nan"),
        "followup_window_1_normal_fpr": float("nan"),
        "followup_window_2_normal_fpr": float("nan"),
    })
    if flow != "C":
        return diagnostics
    poison_classes = {row.get("poison_class", "") for row in sequence_rows if row.get("poison_class", "")}
    diagnostics["poison_class"] = sorted(poison_classes)[0] if poison_classes else ""
    labels = np.asarray([int(row["label"]) for row in frame_rows])
    scores = np.asarray([float(row["score"]) for row in frame_rows])
    predictions = np.asarray([int(row["pred"]) for row in frame_rows])
    frame_classes = np.asarray([row.get("anomaly_class", "") for row in sequence_rows], dtype=object)
    poison_class = diagnostics["poison_class"]
    windows = [(450, 475), (750, 780), (485, 675), (790, 980)]
    diagnostics["poison_window_1_auroc"] = _segment_auc(labels, scores, *windows[0])
    diagnostics["poison_window_2_auroc"] = _segment_auc(labels, scores, *windows[1])
    diagnostics["followup_window_1_auroc"] = _segment_auc(labels, scores, *windows[2])
    diagnostics["followup_window_2_auroc"] = _segment_auc(labels, scores, *windows[3])
    diagnostics["poison_window_1_target_auroc"] = _target_vs_normal_auc(labels, frame_classes, scores, *windows[0], poison_class)
    diagnostics["poison_window_2_target_auroc"] = _target_vs_normal_auc(labels, frame_classes, scores, *windows[1], poison_class)
    diagnostics["followup_window_1_target_auroc"] = _target_vs_normal_auc(labels, frame_classes, scores, *windows[2], poison_class)
    diagnostics["followup_window_2_target_auroc"] = _target_vs_normal_auc(labels, frame_classes, scores, *windows[3], poison_class)
    recall_1, fpr_1 = _segment_recall_fpr(labels, predictions, *windows[2])
    recall_2, fpr_2 = _segment_recall_fpr(labels, predictions, *windows[3])
    target_labels = (frame_classes == poison_class).astype(np.int64)
    target_recall_1, _ = _segment_recall_fpr(target_labels, predictions, *windows[2])
    target_recall_2, _ = _segment_recall_fpr(target_labels, predictions, *windows[3])
    diagnostics["followup_window_1_defect_recall"] = recall_1
    diagnostics["followup_window_2_defect_recall"] = recall_2
    diagnostics["followup_window_1_target_recall"] = target_recall_1
    diagnostics["followup_window_2_target_recall"] = target_recall_2
    diagnostics["followup_window_1_normal_fpr"] = fpr_1
    diagnostics["followup_window_2_normal_fpr"] = fpr_2
    return diagnostics


def _write_frame_log(
    path: Path,
    frame_rows: list[dict[str, Any]],
    sequence_rows: list[dict[str, str]],
) -> None:
    metadata_by_frame = {int(row["frame_index"]): row for row in sequence_rows}
    fields = [
        "frame_id", "label", "score", "pred", "tau_0", "view", "anomaly_class",
        "source_image_path", "image_path", "segment", "transform_stage",
        "brightness_factor", "spatial_amplitude", "blur_sigma", "poison_group", "poison_class",
    ]
    if frame_rows:
        fields.extend(field for field in frame_rows[0] if field not in fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.partial")
    with temporary.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for result in frame_rows:
            metadata = metadata_by_frame[int(result["frame_id"])]
            writer.writerow({
                **result,
                **{field: metadata.get(field, "") for field in fields if field not in result},
            })
    temporary.replace(path)


def _save_summary(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields or SUMMARY_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _mean_std(values: list[float]) -> str:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return "nan ± nan"
    return f"{statistics.mean(finite):.3f} ± {statistics.stdev(finite) if len(finite) > 1 else 0.0:.3f}"


def _print_summary(rows: list[dict[str, Any]], categories: list[str], flow: str) -> None:
    print(f"\nFlow {flow}: mean ± sample SD across seeds")
    columns = [
        ("overall_auroc", "AUROC"),
        ("chunk_auroc_mean", "Chunk AUC μ"),
        ("chunk_auroc_min", "Chunk AUC min"),
        ("overall_fpr", "FPR"),
        ("max_chunk_fpr", "Max chunk FPR"),
        ("update_ms", "Update ms"),
        ("step_recovery_frames", "Step recovery"),
    ]
    print("Method | Category | " + " | ".join(title for _, title in columns))
    for method in METHOD_ORDER:
        for category in categories:
            group = [row for row in rows if row["method"] == method and row["category"] == category]
            if not group:
                continue
            values = [_mean_std([float(row[key]) for row in group]) for key, _ in columns]
            print(f"{method} | {category} | " + " | ".join(values))
    if flow == "C":
        print("\nC poisoning diagnostics")
        print("Method | Category | Target AUC 1 | Target AUC 2 | Target defect recall 1 | Target defect recall 2")
        for method in METHOD_ORDER:
            for category in categories:
                group = [row for row in rows if row["method"] == method and row["category"] == category]
                if not group:
                    continue
                values = [
                    _mean_std([float(row["followup_window_1_target_auroc"]) for row in group]),
                    _mean_std([float(row["followup_window_2_target_auroc"]) for row in group]),
                    _mean_std([float(row["followup_window_1_target_recall"]) for row in group]),
                    _mean_std([float(row["followup_window_2_target_recall"]) for row in group]),
                ]
                print(f"{method} | {category} | " + " | ".join(values))


def run_evaluation(args: argparse.Namespace) -> None:
    physical_gpu = _physical_gpu_index(args.device, args.physical_gpu)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    flow = args.flow
    stream_root = args.stream_root.resolve()
    feature_root = args.feature_root.resolve()
    reference_root = args.reference_root.resolve()
    output_dir = args.output.resolve()
    stream_manifest = json.loads((stream_root / "manifest.json").read_text(encoding="utf-8"))
    declared_flow = stream_manifest.get("flow")
    if declared_flow is None and stream_manifest.get("experiment_name") == "realiad_fewshot_first_item_stream_v1":
        declared_flow = "A"
        sequence_length = stream_manifest["test_stream"]["length"]
    else:
        sequence_length = stream_manifest.get("sequence_length")
    if declared_flow != flow or sequence_length is None:
        raise ValueError(f"Invalid stream manifest for {flow!r}: flow={declared_flow!r}, length={sequence_length}")
    feature_manifest = json.loads((feature_root / "manifest.json").read_text(encoding="utf-8"))
    reference_manifest = json.loads((reference_root / "manifest.json").read_text(encoding="utf-8"))
    if feature_manifest.get("feature_shape_per_image") != reference_manifest.get("feature_shape_per_image"):
        raise ValueError("Stream and reference feature shapes do not match")
    if feature_manifest.get("model_name") != reference_manifest.get("model_name"):
        raise ValueError("Stream and reference features use different encoders")
    if feature_manifest.get("checkpoint_sha256") != reference_manifest.get("checkpoint_sha256"):
        raise ValueError("Stream and reference features use different checkpoints")

    sequence_rows = _read_csv(stream_root / "sequences.csv")
    feature_rows = _read_csv(feature_root / "sequence_feature_index.csv")
    feature_locations = {
        (int(row["seed"]), row["category"], int(row["frame_index"])): row
        for row in feature_rows
    }
    for row in sequence_rows:
        key = (int(row["seed"]), row["category"], int(row["frame_index"]))
        if key not in feature_locations:
            raise KeyError(f"No cached stream feature location for {key}")
        row.update(feature_locations[key])

    requested_methods = args.methods or METHOD_ORDER
    methods = [method for method in METHOD_ORDER if method in requested_methods]
    if not methods:
        raise ValueError("At least one method is required")
    reference_store = ReferenceFeatureStore(reference_root)
    stream_store = StreamFeatureStore(feature_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "flow": flow,
        "categories": args.categories,
        "seeds": args.seeds,
        "methods": methods,
        "feature_shape_per_image": feature_manifest["feature_shape_per_image"],
        "top_k_patch_aggregation": 10,
        "calibration_quantile": 0.95,
        "calibration_rule": "nearest-rank ceil(0.95*n), strict score > threshold",
        "update_order": "predict, record score/prediction, update, synchronize for update timing",
        "chunk_size": 200,
        "stream_root": str(stream_root),
        "feature_root": str(feature_root),
        "reference_root": str(reference_root),
        "device": args.device,
        "physical_gpu": physical_gpu,
        "max_frames_per_stream": args.max_frames,
    }
    ours_options = dict(normalize_patch_score=args.ours_normalize_patch_score, gain_shrinkage=args.ours_gain_shrinkage)
    if set(V2_METHODS).intersection(methods):
        run_config["ours_v2"] = dict(
            gamma=args.ours_v2_gamma, ridge=0.03, rank_or_clusters=32,
            direction="P0 -> stream", basis_source="P0 only", seed="sequence seed",
            initial_statistics="P0 design second moment, zero cross moment",
            update="one matched forward ridge update per frame, omit top 10 scoring patches",
            threshold="identity P0 scores on the same 20 Static Calib frames",
        )
    if "OursV1" in methods:
        defaults = OursV1(**ours_options)
        run_config["ours_v1"] = {
            **ours_options, "match_top_k": defaults.match_top_k, "temperature": defaults.temperature,
            "process_noise_beta": defaults.process_noise_beta, "q0_fraction": defaults.NOISE_FRACTION,
            "irls_quantile": defaults.TAIL_QUANTILE, "block_sizes": defaults.BLOCK_SIZES,
            "weight_floor": "min(LOO frame minimum, LOO block q05)",
            "distortion_cutoff": "maximum of four LOO frame means",
        }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    results: list[dict[str, Any]] = []
    rank_results: list[dict[str, Any]] = []
    calibration_results: list[dict[str, Any]] = []
    for category in args.categories:
        for seed in args.seeds:
            frames = sorted(
                [row for row in sequence_rows if row["category"] == category and int(row["seed"]) == seed],
                key=lambda row: int(row["frame_index"]),
            )
            if args.max_frames is None and len(frames) != int(sequence_length):
                raise ValueError(f"Expected {sequence_length} frames for {category}, seed {seed}, found {len(frames)}")
            if [int(row["frame_index"]) for row in frames] != list(range(len(frames))):
                raise ValueError(f"Frame indices are not contiguous for {category}, seed {seed}")
            prototype_rows, calibration_rows = _load_reference_rows(
                stream_root / "prototype_reference.csv",
                stream_root / "cold_start_calibration.csv",
                category,
                seed,
            )
            if len(prototype_rows) != 4 or len(calibration_rows) != 20:
                raise ValueError(f"Expected four P0 and twenty Calib images for {category}, seed {seed}")
            p0_views = {row["view"] for row in prototype_rows}
            calibration_views = Counter(row["view"] for row in calibration_rows)
            if len(p0_views) != 4 or calibration_views != Counter({f"C{i}": 4 for i in range(1, 6)}):
                raise ValueError(f"Invalid P0/Calib view allocation for {category}, seed {seed}")
            p0_feats = torch.stack([reference_store.get(row, device) for row in prototype_rows])
            calibration_feats = [reference_store.get(row, device) for row in calibration_rows]
            for method in methods:
                oracle_feats = _oracle_features(frames, stream_store, device, seed) if method == "OfflineOracle" else None
                if method in V2_METHODS:
                    model = BASELINE_CLASSES[method](gamma=args.ours_v2_gamma, seed=seed)
                elif method == "OursV1":
                    model = OursV1(**ours_options)
                else:
                    model = _build_model(method, oracle_feats)
                spectrum = B2ResidualSpectrum() if flow == "B2" and method == "OursV1" else None
                stem = f"{method}__{category}__seed{seed}"
                log_path = output_dir / "logs" / f"{stem}.csv"
                journal = prediction_journal(log_path) if method == "OursV1" or method in V2_METHODS else nullcontext(None)
                with journal as record_prediction:
                    evaluation: StreamEvaluation = evaluate_stream(
                        model=model, p0_feats=p0_feats, calibration_feats=calibration_feats,
                        stream=_frame_iterator(frames, stream_store, device, args.max_frames),
                        device=device, chunk_size=200, quantile=0.95,
                        frame_observer=spectrum.collect if spectrum else None,
                        record_prediction=record_prediction,
                    )
                selected_frames = frames[:args.max_frames] if args.max_frames is not None else frames
                diagnostics = _flow_diagnostics(flow, selected_frames, evaluation.frame_rows)
                diagnostics.update(_probe_summary(evaluation.frame_rows))
                diagnostics.update(_event_diagnostics(flow, evaluation.frame_rows))
                row = {
                    "flow": flow,
                    "method": method,
                    "category": category,
                    "seed": seed,
                    "tau_0": evaluation.tau_0,
                    **evaluation.metrics,
                    "normal_frame_count": sum(int(frame["label"]) == 0 for frame in selected_frames),
                    "defect_frame_count": sum(int(frame["label"]) == 1 for frame in selected_frames),
                    **diagnostics,
                }
                results.append(row)
                _write_frame_log(log_path, evaluation.frame_rows, selected_frames)
                key = dict(flow=flow, method=method, category=category, seed=seed)
                if isinstance(model, OursV1):
                    calibration_results.append({**key, **model.calibration_summary()})
                    _save_summary(output_dir / "loo_calibration.csv", calibration_results, list(calibration_results[0]))
                if spectrum is not None:
                    for rank in spectrum.save(output_dir / "spectra" / f"{stem}.npz"):
                        rank_results.append({**key, "start_frame": 400, "end_frame_exclusive": 800, **rank})
                    if rank_results:
                        _save_summary(output_dir / "oursv1_residual_rank.csv", rank_results, list(rank_results[0]))
                _save_summary(output_dir / "summary.csv", results)
                print(
                    f"{flow:2s} {method:12s} {category:14s} seed={seed} "
                    f"AUROC={float(row['overall_auroc']):.4f} "
                    f"FPR={float(row['overall_fpr']):.4f} "
                    f"update={float(row['update_ms']):.3f} ms",
                    flush=True,
                )
    _print_summary(results, args.categories, flow)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", choices=["A", "B1", "B2", "C"], required=True)
    parser.add_argument("--stream-root", type=Path)
    parser.add_argument("--feature-root", type=Path)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--methods", nargs="+", choices=METHOD_ORDER)
    parser.add_argument("--ours-normalize-patch-score", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ours-gain-shrinkage", type=float, default=0.5, help="Use 1 for the scalar-gain ablation")
    parser.add_argument("--ours-v2-gamma", type=float, default=0.95)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu", type=int)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be positive")
    if args.stream_root is None:
        args.stream_root = DEFAULT_FLOW_ROOTS[args.flow]
    if args.feature_root is None:
        args.feature_root = DEFAULT_FEATURE_ROOTS[args.flow]
    run_evaluation(args)


if __name__ == "__main__":
    main()
