"""Cache DINOv2 patch features for the P0 and cold-start reference images."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import timm
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache_realiad_patch_features as stream_cache  # noqa: E402


DEFAULT_STREAM_ROOT = PROJECT_ROOT / "artifacts/realiad_fewshot_stream_v1"
DEFAULT_FEATURE_ROOT = DEFAULT_STREAM_ROOT / "dinov2_patch_features_fp16"
DEFAULT_OUTPUT = DEFAULT_FEATURE_ROOT / "references"


def _reference_rows(stream_root: Path) -> list[dict[str, str]]:
    rows_by_key: dict[tuple[str, str], dict[str, str]] = {}
    for filename in ("prototype_reference.csv", "cold_start_calibration.csv"):
        with (stream_root / filename).open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                key = (row["category"], row["image_path"])
                rows_by_key.setdefault(key, row)
    return [rows_by_key[key] for key in sorted(rows_by_key)]


def _encode_images(
    model: torch.nn.Module,
    rows: list[dict[str, str]],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    encoded: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        tensors = [
            stream_cache._preprocess_image((PROJECT_ROOT / row["image_path"]).resolve())
            for row in batch
        ]
        images = torch.stack(tensors).to(device)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            features = model.forward_features(images)[:, stream_cache.PREFIX_TOKEN_COUNT :, :]
        expected = (stream_cache.PATCH_COUNT, stream_cache.EMBEDDING_DIM)
        if tuple(features.shape[1:]) != expected:
            raise ValueError(f"Unexpected reference feature shape {tuple(features.shape)}")
        if not torch.isfinite(features).all():
            raise ValueError("DINOv2 produced non-finite reference features")
        encoded.append(features.to(device="cpu", dtype=torch.float16).contiguous().numpy())
        print(f"Encoded {min(start + len(batch), len(rows))}/{len(rows)} reference images", flush=True)
    return np.concatenate(encoded, axis=0)


def cache_reference_features(
    stream_root: Path,
    feature_root: Path,
    output_dir: Path,
    checkpoint: Path,
    device_name: str,
    batch_size: int,
    declared_physical_gpu: int | None,
) -> None:
    stream_root = stream_root.resolve()
    feature_root = feature_root.resolve()
    output_dir = output_dir.resolve()
    checkpoint = checkpoint.resolve()
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DINOv2 checkpoint not found: {checkpoint}")
    if not (stream_root / "prototype_reference.csv").is_file():
        raise FileNotFoundError(f"P0 index not found in {stream_root}")
    if not (stream_root / "cold_start_calibration.csv").is_file():
        raise FileNotFoundError(f"Calibration index not found in {stream_root}")
    cache_manifest_path = feature_root / "manifest.json"
    if not cache_manifest_path.is_file():
        raise FileNotFoundError(f"Stream feature cache manifest not found: {cache_manifest_path}")
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    expected_shape = [stream_cache.PATCH_COUNT, stream_cache.EMBEDDING_DIM]
    if cache_manifest.get("feature_shape_per_image") != expected_shape:
        raise ValueError(
            "Reference feature extraction must match the stream cache patch and embedding dimensions"
        )
    if cache_manifest.get("model_name") != stream_cache.MODEL_NAME:
        raise ValueError("Reference feature extraction must use the same encoder as the stream cache")

    physical_gpu = stream_cache._physical_gpu_id(device_name, declared_physical_gpu)
    if physical_gpu == 1:
        raise ValueError("Physical GPU 1 is excluded from this experiment")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    rows = _reference_rows(stream_root)
    for row in rows:
        if not (PROJECT_ROOT / row["image_path"]).is_file():
            raise FileNotFoundError(f"Reference image not found: {row['image_path']}")

    model = timm.create_model(
        stream_cache.MODEL_NAME,
        pretrained=False,
        num_classes=0,
        img_size=stream_cache.IMAGE_SIZE,
    )
    loaded_checkpoint_hash = stream_cache._load_checkpoint(model, checkpoint)
    if loaded_checkpoint_hash != cache_manifest.get("checkpoint_sha256"):
        raise ValueError("Reference checkpoint differs from the stream feature cache checkpoint")
    model.to(device).eval()
    features = _encode_images(model, rows, device, batch_size)

    output_dir.mkdir(parents=True, exist_ok=True)
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped_indices[row["category"]].append(index)

    index_rows: list[dict[str, str | int]] = []
    for category, source_indices in sorted(grouped_indices.items()):
        category_features = features[source_indices]
        array_path = output_dir / f"{category}.npy"
        partial_path = array_path.with_name(array_path.name + ".partial")
        with partial_path.open("wb") as target:
            np.save(target, category_features, allow_pickle=False)
            target.flush()
            os.fsync(target.fileno())
        os.replace(partial_path, array_path)
        for row_index, source_index in enumerate(source_indices):
            row = rows[source_index]
            index_rows.append(
                {
                    "category": category,
                    "image_path": row["image_path"],
                    "row_in_array": row_index,
                }
            )

    index_path = output_dir / "reference_feature_index.csv"
    stream_cache._write_csv(
        index_path,
        ["category", "image_path", "row_in_array"],
        index_rows,
    )
    manifest = {
        "source_indices": [
            "prototype_reference.csv",
            "cold_start_calibration.csv",
        ],
        "model_name": stream_cache.MODEL_NAME,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": cache_manifest["checkpoint_sha256"],
        "feature_shape_per_image": [stream_cache.PATCH_COUNT, stream_cache.EMBEDDING_DIM],
        "feature_dtype": "float16",
        "stream_feature_shape_per_image": cache_manifest["feature_shape_per_image"],
        "image_count": len(rows),
        "categories": {category: len(indices) for category, indices in grouped_indices.items()},
        "device": device_name,
        "physical_gpu": physical_gpu,
    }
    manifest_path = output_dir / "manifest.json"
    temporary_manifest = manifest_path.with_name(manifest_path.name + ".partial")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_manifest, manifest_path)
    print(f"Saved {len(rows)} unique P0/Calib feature maps to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-root", type=Path, default=DEFAULT_STREAM_ROOT)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "weights/dino/dinov2_vitb14_reg4_pretrain.pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    cache_reference_features(
        stream_root=args.stream_root,
        feature_root=args.feature_root,
        output_dir=args.output,
        checkpoint=args.checkpoint,
        device_name=args.device,
        batch_size=args.batch_size,
        declared_physical_gpu=args.physical_gpu,
    )


if __name__ == "__main__":
    main()
