"""Strict predict-then-update evaluation for single-image feature streams."""

from __future__ import annotations

import csv
import math
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


SCORE_FIELDS = ["frame_id", "label", "score", "pred", "tau_0"]


@contextmanager
def prediction_journal(path: Path) -> Iterator[Callable[[dict[str, float | int]], None]]:
    """Publish each prediction immediately, before the update for that frame."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", buffering=1, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCORE_FIELDS, lineterminator="\n")
        writer.writeheader()
        yield writer.writerow


@dataclass(frozen=True)
class StreamFrame:
    frame_id: int
    label: int
    features: torch.Tensor


@dataclass(frozen=True)
class StreamEvaluation:
    tau_0: float
    frame_rows: list[dict[str, float | int]]
    metrics: dict[str, float | int]


class BaseStreamingAD(ABC):
    """Interface shared by online methods and frozen reference baselines."""

    def __init__(self, top_k: int = 10) -> None:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self.top_k = top_k

    @abstractmethod
    def init_from_p0(self, p0_feats: torch.Tensor) -> None:
        """Initialize model state from image-level P0 features."""

    @abstractmethod
    def predict(self, f_t: torch.Tensor) -> tuple[float, torch.Tensor]:
        """Score one frame without incorporating it into model state."""

    @abstractmethod
    def update(self, f_t: torch.Tensor) -> None:
        """Update model state after the current frame has been scored."""

    def image_score(self, patch_scores: torch.Tensor) -> float:
        count = min(self.top_k, patch_scores.numel())
        return float(torch.topk(patch_scores, count).values.mean().item())


def nearest_rank_threshold(calibration_scores: list[float], quantile: float = 0.95) -> float:
    """Return the 1-indexed nearest-rank quantile, without interpolating."""
    if not calibration_scores:
        raise ValueError("Calibration requires at least one score")
    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0, 1]")
    rank = math.ceil(quantile * len(calibration_scores))
    ordered = sorted(calibration_scores)
    return float(ordered[rank - 1])


def evaluate_stream(
    model: BaseStreamingAD,
    p0_feats: torch.Tensor,
    calibration_feats: Iterable[torch.Tensor],
    stream: Iterable[StreamFrame],
    device: torch.device,
    chunk_size: int = 200,
    quantile: float = 0.95,
    frame_observer: Callable[[StreamFrame, BaseStreamingAD], None] | None = None,
    record_prediction: Callable[[dict[str, float | int]], None] | None = None,
) -> StreamEvaluation:
    """Run calibration and a single-image causal stream in fixed order."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    model.init_from_p0(p0_feats)

    calibration_scores = [model.predict(frame)[0] for frame in calibration_feats]
    tau_0 = nearest_rank_threshold(calibration_scores, quantile)

    frame_rows: list[dict[str, float | int]] = []
    update_seconds: list[float] = []
    for frame in stream:
        score, _ = model.predict(frame.features)
        prediction = int(score > tau_0)
        row: dict[str, float | int] = {
            "frame_id": frame.frame_id,
            "label": frame.label,
            "score": score,
            "pred": prediction,
            "tau_0": tau_0,
        }
        frame_rows.append(row)
        if record_prediction is not None:
            record_prediction(row)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        model.update(frame.features)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        update_seconds.append(time.perf_counter() - start_time)
        row.update(getattr(model, "last_diagnostics", {}))
        if frame_observer is not None:
            frame_observer(frame, model)

    if not frame_rows:
        raise ValueError("Cannot evaluate an empty stream")
    labels = np.asarray([row["label"] for row in frame_rows], dtype=np.int64)
    scores = np.asarray([row["score"] for row in frame_rows], dtype=np.float64)
    predictions = np.asarray([row["pred"] for row in frame_rows], dtype=np.int64)
    if np.unique(labels).size != 2:
        raise ValueError("Overall AUROC requires both normal and defect frames")
    auc_values: list[float] = []
    fpr_values: list[float] = []
    for start in range(0, len(labels), chunk_size):
        end = min(start + chunk_size, len(labels))
        chunk_labels = labels[start:end]
        if np.unique(chunk_labels).size == 2:
            auc_values.append(float(roc_auc_score(chunk_labels, scores[start:end])))
        normal_mask = chunk_labels == 0
        if normal_mask.any():
            fpr_values.append(float(predictions[start:end][normal_mask].mean()))
    normal_mask = labels == 0
    metrics = {
        "overall_auroc": float(roc_auc_score(labels, scores)),
        "chunk_auroc_mean": float(np.mean(auc_values)) if auc_values else float("nan"),
        "chunk_auroc_min": float(np.min(auc_values)) if auc_values else float("nan"),
        "overall_fpr": float(predictions[normal_mask].mean()) if normal_mask.any() else float("nan"),
        "max_chunk_fpr": float(np.max(fpr_values)) if fpr_values else float("nan"),
        "update_ms": float(np.mean(update_seconds) * 1000.0),
        "frame_count": int(len(frame_rows)),
    }
    return StreamEvaluation(tau_0=tau_0, frame_rows=frame_rows, metrics=metrics)


def write_frame_log(path: Path, frame_rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.partial")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(frame_rows[0]) if frame_rows else SCORE_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(frame_rows)
    temporary.replace(path)
