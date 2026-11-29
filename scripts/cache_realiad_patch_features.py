"""Cache DINOv2 ViT-B/14-Reg4 patch tokens for Real-IAD test streams."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import timm
import timm.models.vision_transformer as vision_transformer
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEQUENCE_INDEX = PROJECT_ROOT / "artifacts/realiad_fewshot_stream_v1/sequences.csv"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "weights/dino/dinov2_vitb14_reg4_pretrain.pth"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/realiad_fewshot_stream_v1/dinov2_patch_features_fp16"
MODEL_NAME = "vit_base_patch14_reg4_dinov2"
IMAGE_SIZE = 518
PATCH_SIZE = 14
EMBEDDING_DIM = 768
PATCH_GRID = IMAGE_SIZE // PATCH_SIZE
PATCH_COUNT = PATCH_GRID * PATCH_GRID
PREFIX_TOKEN_COUNT = 5
NORMALIZATION_MEAN = (0.485, 0.456, 0.406)
NORMALIZATION_STD = (0.229, 0.224, 0.225)
SEQUENCE_FEATURE_FIELDS = [
    "seed",
    "category",
    "frame_index",
    "label",
    "image_path",
    "feature_shard",
    "row_in_shard",
]
FEATURE_INDEX_FIELDS = [
    "category",
    "category_unique_index",
    "image_path",
    "sample_group",
    "feature_shard",
    "row_in_shard",
    "sequence_occurrences",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_strings(values: list[str]) -> str:
    payload = "\n".join(values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _portable_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _read_sequence_index(path: Path) -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"seed", "category", "frame_index", "label", "image_path", "sample_group"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Unexpected or empty sequence index: {path}")

    occurrences = Counter((row["category"], row["image_path"]) for row in rows)
    by_category: dict[str, list[dict[str, str]]] = defaultdict(list)
    unique_keys: set[tuple[str, str]] = set()
    for row in rows:
        unique_key = (row["category"], row["image_path"])
        if unique_key in unique_keys:
            continue
        unique_keys.add(unique_key)
        image_path = (PROJECT_ROOT / row["image_path"]).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Stream image does not exist: {image_path}")
        row["absolute_image_path"] = str(image_path)
        row["sequence_occurrences"] = str(occurrences[(row["category"], row["image_path"])])
        by_category[row["category"]].append(row)

    for category_rows in by_category.values():
        category_rows.sort(key=lambda row: row["image_path"])
    return rows, by_category


def _physical_gpu_id(device: str, declared_physical_gpu: int | None) -> int | None:
    if not device.startswith("cuda"):
        return None
    if declared_physical_gpu is not None:
        return declared_physical_gpu

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    logical_index = int(device.split(":", maxsplit=1)[1]) if ":" in device else 0
    if visible_devices:
        visible_ids = [value.strip() for value in visible_devices.split(",")]
        if logical_index >= len(visible_ids):
            raise ValueError(f"CUDA device {device} is outside CUDA_VISIBLE_DEVICES={visible_devices}")
        value = visible_ids[logical_index]
        if re.fullmatch(r"\d+", value):
            return int(value)
        return None
    return logical_index


def _load_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> str:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected a tensor state dictionary in {checkpoint_path}")
    converted = vision_transformer.checkpoint_filter_fn(checkpoint, model)
    model.load_state_dict(converted, strict=True)
    return _sha256(checkpoint_path)


def _preprocess_image(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BICUBIC,
        )
        pixels = np.asarray(image, dtype=np.uint8).copy()

    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(NORMALIZATION_MEAN, dtype=torch.float32).view(3, 1, 1)
    standard_deviation = torch.tensor(NORMALIZATION_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / standard_deviation


def _load_or_write_run_config(output_dir: Path, run_config: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "run_config.json"
    if config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != run_config:
            raise ValueError(
                f"Existing cache configuration differs from this run. Use another output path: {output_dir}"
            )
        return

    existing_files = list(output_dir.iterdir())
    if existing_files:
        raise FileExistsError(
            f"Output directory contains files but has no matching run_config.json: {output_dir}"
        )
    _write_json(config_path, run_config)


def _read_existing_shard(
    shard_path: Path,
    sidecar_path: Path,
    expected_metadata: dict[str, Any],
) -> bool:
    if not shard_path.is_file() and not sidecar_path.is_file():
        return False
    if not shard_path.is_file() or not sidecar_path.is_file():
        shard_path.unlink(missing_ok=True)
        sidecar_path.unlink(missing_ok=True)
        return False

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    for key, value in expected_metadata.items():
        if sidecar.get(key) != value:
            raise ValueError(f"Feature shard metadata mismatch for {shard_path}: {key}")

    features = np.load(shard_path, mmap_mode="r", allow_pickle=False)
    expected_shape = (expected_metadata["image_count"], PATCH_COUNT, EMBEDDING_DIM)
    if features.shape != expected_shape or features.dtype != np.float16:
        raise ValueError(
            f"Unexpected feature shard array in {shard_path}: shape={features.shape}, dtype={features.dtype}"
        )
    return True


def _encode_batch(
    model: torch.nn.Module,
    image_rows: list[dict[str, str]],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    output_batches = []
    for start in range(0, len(image_rows), batch_size):
        batch_rows = image_rows[start : start + batch_size]
        images = torch.stack(
            [_preprocess_image(Path(row["absolute_image_path"])) for row in batch_rows]
        ).to(device)

        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            features = model.forward_features(images)[:, PREFIX_TOKEN_COUNT:, :]

        if tuple(features.shape[1:]) != (PATCH_COUNT, EMBEDDING_DIM):
            raise ValueError(f"Unexpected DINOv2 patch feature shape: {tuple(features.shape)}")
        if not torch.isfinite(features).all():
            raise ValueError("DINOv2 produced non-finite patch features")
        output_batches.append(features.to(device="cpu", dtype=torch.float16).contiguous())

    return torch.cat(output_batches, dim=0).numpy()


def _process_category(
    category: str,
    image_rows: list[dict[str, str]],
    model: torch.nn.Module,
    device: torch.device,
    output_dir: Path,
    batch_size: int,
    shard_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    category_dir = output_dir / category
    category_dir.mkdir(parents=True, exist_ok=True)
    feature_index_rows: list[dict[str, Any]] = []
    shard_manifest: list[dict[str, Any]] = []

    for shard_number, start in enumerate(range(0, len(image_rows), shard_size)):
        shard_rows = image_rows[start : start + shard_size]
        shard_name = f"shard_{shard_number:04d}.npy"
        shard_path = category_dir / shard_name
        sidecar_path = category_dir / f"shard_{shard_number:04d}.json"
        shard_relative = shard_path.relative_to(output_dir).as_posix()
        image_paths = [row["image_path"] for row in shard_rows]
        expected_metadata = {
            "category": category,
            "shard_number": shard_number,
            "category_row_start": start,
            "image_count": len(shard_rows),
            "image_paths_sha256": _sha256_strings(image_paths),
            "feature_shape": [len(shard_rows), PATCH_COUNT, EMBEDDING_DIM],
            "feature_dtype": "float16",
        }

        reused = _read_existing_shard(shard_path, sidecar_path, expected_metadata)
        if not reused:
            partial_path = shard_path.with_name(shard_path.name + ".partial")
            partial_sidecar = sidecar_path.with_name(sidecar_path.name + ".partial")
            if partial_path.exists():
                partial_path.unlink()
            if partial_sidecar.exists():
                partial_sidecar.unlink()

            features = _encode_batch(model, shard_rows, device, batch_size)
            with partial_path.open("wb") as stream:
                np.save(stream, features, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(partial_path, shard_path)

            expected_metadata["feature_sha256"] = _sha256(shard_path)
            _write_json(partial_sidecar, expected_metadata)
            os.replace(partial_sidecar, sidecar_path)
        else:
            existing_sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            expected_metadata["feature_sha256"] = existing_sidecar["feature_sha256"]

        for row_in_shard, row in enumerate(shard_rows):
            feature_index_rows.append(
                {
                    "category": category,
                    "category_unique_index": start + row_in_shard,
                    "image_path": row["image_path"],
                    "sample_group": row["sample_group"],
                    "feature_shard": shard_relative,
                    "row_in_shard": row_in_shard,
                    "sequence_occurrences": row["sequence_occurrences"],
                }
            )

        shard_manifest.append(
            {
                "path": shard_relative,
                **expected_metadata,
                "reused_existing_shard": reused,
            }
        )
        if (shard_number + 1) % 4 == 0 or start + len(shard_rows) == len(image_rows):
            print(
                f"{category}: encoded or verified {min(start + len(shard_rows), len(image_rows))}"
                f"/{len(image_rows)} unique images",
                flush=True,
            )

    return feature_index_rows, shard_manifest


def _physical_gpu_note(device: str, physical_gpu: int | None) -> str:
    return f"physical GPU {physical_gpu}" if physical_gpu is not None else f"device {device}"


def build_cache(
    sequence_index: Path,
    checkpoint_path: Path,
    output_dir: Path,
    device_name: str,
    batch_size: int,
    shard_size: int,
    declared_physical_gpu: int | None,
) -> Path:
    sequence_index = sequence_index.resolve()
    checkpoint_path = checkpoint_path.resolve()
    output_dir = output_dir.resolve()
    if batch_size < 1 or shard_size < 1:
        raise ValueError("Batch size and shard size must be positive")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"DINOv2 checkpoint not found: {checkpoint_path}")
    if not sequence_index.is_file():
        raise FileNotFoundError(f"Sequence index not found: {sequence_index}")

    physical_gpu = _physical_gpu_id(device_name, declared_physical_gpu)
    if physical_gpu == 1:
        raise ValueError("Physical GPU 1 is excluded from this experiment")

    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in the uv environment")
    device = torch.device(device_name)
    if device.type == "cuda":
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"Requested {device_name}, but only {torch.cuda.device_count()} CUDA devices are visible")
        torch.cuda.set_device(device)

    sequence_rows, category_rows = _read_sequence_index(sequence_index)
    checkpoint_hash = _sha256(checkpoint_path)
    run_config = {
        "cache_format_version": 2,
        "unique_image_key": "category plus image_path",
        "sequence_index": _portable_path(sequence_index),
        "sequence_index_sha256": _sha256(sequence_index),
        "checkpoint": _portable_path(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "model_name": MODEL_NAME,
        "timm_version": timm.__version__,
        "image_size": IMAGE_SIZE,
        "interpolation": "Pillow bicubic",
        "crop": "none",
        "color_mode": "RGB",
        "normalization_mean": list(NORMALIZATION_MEAN),
        "normalization_std": list(NORMALIZATION_STD),
        "checkpoint_load": "timm DINOv2 filter with strict=True",
        "inference_precision": "CUDA autocast float16, CPU float32 fallback",
        "output_dtype": "float16",
        "feature_definition": "final normalized DINOv2 patch tokens; CLS and four register tokens removed",
        "patch_grid": [PATCH_GRID, PATCH_GRID],
        "patch_count": PATCH_COUNT,
        "embedding_dim": EMBEDDING_DIM,
        "batch_size": batch_size,
        "shard_size": shard_size,
    }
    _load_or_write_run_config(output_dir, run_config)

    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=0,
        img_size=IMAGE_SIZE,
    )
    loaded_hash = _load_checkpoint(model, checkpoint_path)
    if loaded_hash != checkpoint_hash:
        raise RuntimeError("Checkpoint changed while the DINOv2 model was loading")
    model.to(device).eval()

    print(
        f"Loaded {MODEL_NAME} with strict checkpoint matching on {_physical_gpu_note(device_name, physical_gpu)}. "
        f"Caching {sum(len(rows) for rows in category_rows.values())} unique images from "
        f"{len(sequence_rows)} sequence rows.",
        flush=True,
    )

    all_feature_index_rows: list[dict[str, Any]] = []
    all_shard_manifest: list[dict[str, Any]] = []
    category_counts: dict[str, dict[str, int]] = {}
    for category in sorted(category_rows):
        image_rows = category_rows[category]
        feature_index_rows, shard_manifest = _process_category(
            category,
            image_rows,
            model,
            device,
            output_dir,
            batch_size,
            shard_size,
        )
        all_feature_index_rows.extend(feature_index_rows)
        all_shard_manifest.extend(shard_manifest)
        category_counts[category] = {
            "unique_images": len(image_rows),
            "shards": len(shard_manifest),
        }

    feature_index_rows_by_key = {
        (row["category"], row["image_path"]): row for row in all_feature_index_rows
    }
    sequence_feature_rows = []
    for row in sequence_rows:
        feature = feature_index_rows_by_key[(row["category"], row["image_path"])]
        sequence_feature_rows.append(
            {
                "seed": row["seed"],
                "category": row["category"],
                "frame_index": row["frame_index"],
                "label": row["label"],
                "image_path": row["image_path"],
                "feature_shard": feature["feature_shard"],
                "row_in_shard": feature["row_in_shard"],
            }
        )

    feature_index_path = output_dir / "feature_index.csv"
    sequence_feature_path = output_dir / "sequence_feature_index.csv"
    _write_csv(feature_index_path, FEATURE_INDEX_FIELDS, all_feature_index_rows)
    _write_csv(sequence_feature_path, SEQUENCE_FEATURE_FIELDS, sequence_feature_rows)

    manifest = {
        "model_name": MODEL_NAME,
        "checkpoint": run_config["checkpoint"],
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_load": run_config["checkpoint_load"],
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "device": device_name,
        "physical_gpu": physical_gpu,
        "image_preprocessing": {
            "size": [IMAGE_SIZE, IMAGE_SIZE],
            "resize": "Pillow bicubic",
            "crop": "none",
            "color": "RGB",
            "mean": NORMALIZATION_MEAN,
            "std": NORMALIZATION_STD,
        },
        "feature_definition": run_config["feature_definition"],
        "feature_shape_per_image": [PATCH_COUNT, EMBEDDING_DIM],
        "feature_dtype": "float16",
        "inference_precision": run_config["inference_precision"],
        "sequence_rows": len(sequence_rows),
        "unique_images": len(all_feature_index_rows),
        "sequence_index_sha256": run_config["sequence_index_sha256"],
        "feature_index_sha256": _sha256(feature_index_path),
        "sequence_feature_index_sha256": _sha256(sequence_feature_path),
        "categories": category_counts,
        "shards": all_shard_manifest,
    }
    _write_json(output_dir / "manifest.json", manifest)
    print(
        f"Completed patch-feature cache at {output_dir}. "
        f"{len(all_feature_index_rows)} unique image tensors cover {len(sequence_rows)} sequence rows.",
        flush=True,
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-index", type=Path, default=DEFAULT_SEQUENCE_INDEX)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=128)
    args = parser.parse_args()
    output_dir = build_cache(
        sequence_index=args.sequence_index,
        checkpoint_path=args.checkpoint,
        output_dir=args.output,
        device_name=args.device,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        declared_physical_gpu=args.physical_gpu,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
