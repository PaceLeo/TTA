"""Create immutable feature/score caches for the selected datasets."""

from __future__ import annotations

import json
import hashlib
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import ImageRecord, dataset_records, grouped_records
from .model import WinCLIPEncoder, winclip_patch_map
from .prompts import TEMPLATES, NORMAL_STATES, ANOMALOUS_STATES, create_prompt_ensemble


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_image(record: ImageRecord, transform) -> torch.Tensor:
    with Image.open(record.image_path) as image:
        return transform(image.convert("RGB"))


def _image_batch(records: list[ImageRecord], transform) -> torch.Tensor:
    return torch.stack([_load_image(record, transform) for record in records])


def _to_device_vector(vector: torch.Tensor, device: torch.device) -> torch.Tensor:
    return vector.to(device=device, dtype=torch.float32)


def _score_features(
    features: dict[str, Any],
    delta_text: torch.Tensor,
    temperature: float,
    encoder: WinCLIPEncoder,
) -> dict[str, Any]:
    global_logits = features["global_features"] @ delta_text / temperature
    patch_logits = features["patch_features"] @ delta_text / temperature
    window_logits = {
        scale: value @ delta_text / temperature
        for scale, value in features["window_features"].items()
    }
    all_local_maxima = [patch_logits.amax(dim=1), *(value.amax(dim=1) for value in window_logits.values())]
    max_local_logits = torch.stack(all_local_maxima, dim=0).amax(dim=0)
    image_max_logits = torch.maximum(global_logits, max_local_logits)
    patch_map = winclip_patch_map(global_logits, window_logits, encoder.grid_size, encoder.masks)
    return {
        "global_logits": global_logits,
        "patch_logits": patch_logits,
        "window_logits": window_logits,
        "max_local_logits": max_local_logits,
        "image_max_logits": image_max_logits,
        "patch_probability_maps": torch.sigmoid(patch_logits).reshape(-1, *encoder.grid_size),
        "winclip_harmonic_probability_maps": patch_map,
    }


def _category_text_features(encoder: WinCLIPEncoder, class_name: str) -> dict[str, Any]:
    normal_prompts, anomalous_prompts = create_prompt_ensemble(class_name)
    return encoder.encode_prompt_prototypes(class_name, normal_prompts, anomalous_prompts)


def _run_signature(encoder: WinCLIPEncoder) -> dict[str, Any]:
    prompt_material = {
        "templates": TEMPLATES,
        "normal_states": NORMAL_STATES,
        "anomalous_states": ANOMALOUS_STATES,
    }
    prompt_hash = hashlib.sha256(
        json.dumps(prompt_material, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        **encoder.metadata(),
        "prompt_templates_sha256": prompt_hash,
        "prompt_source": "WinCLIP compositional ensemble, 7 normal and 4 anomaly states × 21 templates",
        "score_formula": "logit = cosine(global_or_window_or_patch, anomaly_text) / 0.07 - cosine(..., normal_text) / 0.07",
        "image_aggregation": "max(global logit, patch-token logits, all 2x2 and 3x3 window logits)",
        "patch_map_aggregation": "WinCLIP harmonic aggregation of sigmoid window scores per scale, then harmonic aggregation with global probability map",
        "stored_scores": "raw logits before sigmoid plus derived probabilities/maps",
    }


def _save_category_split(
    records: list[ImageRecord],
    category_dir: Path,
    encoder: WinCLIPEncoder,
    text_features: dict[str, Any],
    batch_size: int,
    resume: bool,
) -> int:
    category_dir.mkdir(parents=True, exist_ok=True)
    delta_text = _to_device_vector(text_features["delta_text"], encoder.device)
    written = 0
    for shard_index, start in enumerate(range(0, len(records), batch_size)):
        shard_path = category_dir / f"part-{shard_index:05d}.pt"
        if shard_path.is_file():
            if resume:
                continue
            raise FileExistsError(f"Cached shard already exists. Use --resume to continue: {shard_path}")

        shard_records = records[start : start + batch_size]
        images = _image_batch(shard_records, encoder.preprocess)
        features = encoder.encode_images(images)
        scores = _score_features(features, delta_text, encoder.temperature, encoder)
        payload = {
            "schema_version": 1,
            "records": [record.as_dict() for record in shard_records],
            "global_features": features["global_features"].cpu(),
            "patch_features": features["patch_features"].cpu(),
            "window_features": {scale: value.cpu() for scale, value in features["window_features"].items()},
            "global_logits": scores["global_logits"].cpu(),
            "patch_logits": scores["patch_logits"].cpu(),
            "window_logits": {scale: value.cpu() for scale, value in scores["window_logits"].items()},
            "max_local_logits": scores["max_local_logits"].cpu(),
            "image_max_logits": scores["image_max_logits"].cpu(),
            "global_probabilities": torch.sigmoid(scores["global_logits"]).cpu(),
            "image_max_probabilities": torch.sigmoid(scores["image_max_logits"]).cpu(),
            "patch_probability_maps": scores["patch_probability_maps"].cpu(),
            "winclip_harmonic_probability_maps": scores["winclip_harmonic_probability_maps"].cpu(),
        }
        _atomic_torch_save(payload, shard_path)
        written += len(shard_records)
        print(f"  {shard_path.name}: {len(shard_records)} images")
    return written


def run_cache(args) -> None:
    encoder = WinCLIPEncoder(args.backbone, args.weights, args.device)
    output_root = Path(args.output).expanduser().resolve()
    categories_filter = set(args.categories or [])

    for dataset in args.datasets:
        records = dataset_records(args.data_root, dataset)
        groups = grouped_records(records)
        categories = sorted({category for category, _split in groups})
        if categories_filter:
            missing = categories_filter - set(categories)
            if missing:
                raise ValueError(f"Unknown {dataset} categories: {sorted(missing)}")
            categories = [category for category in categories if category in categories_filter]
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("--limit must be positive")
            groups = {
                key: value[: args.limit]
                for key, value in groups.items()
                if key[0] in categories
            }
        else:
            groups = {key: value for key, value in groups.items() if key[0] in categories}

        dataset_root = output_root / dataset
        run_file = dataset_root / "run.json"
        signature = {
            "schema_version": 1,
            "dataset": dataset,
            "is_smoke": args.limit is not None or bool(categories_filter),
            "model": _run_signature(encoder),
            "categories": categories,
            "counts": {
                f"{category}/{split}": len(rows)
                for (category, split), rows in sorted(groups.items())
            },
            "image_manifest_sha256": hashlib.sha256(
                json.dumps(
                    [
                        {
                            "category": row.category,
                            "split": row.split,
                            "label": row.label,
                            "image_path": row.image_path,
                            "image_size": Path(row.image_path).stat().st_size,
                            "image_mtime_ns": Path(row.image_path).stat().st_mtime_ns,
                            "mask_path": row.mask_path,
                        }
                        for (category, split), rows in sorted(groups.items())
                        for row in rows
                    ],
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
            "image_size": list(encoder.image_size),
        }
        if run_file.exists():
            existing = json.loads(run_file.read_text(encoding="utf-8"))
            if existing != signature:
                raise ValueError(f"Cache settings differ from existing run metadata: {run_file}")
        else:
            _atomic_json_save(signature, run_file)

        category_count = Counter(row.category for rows in groups.values() for row in rows)
        print(f"{dataset}: {len(categories)} categories, {sum(category_count.values())} images")
        text_root = dataset_root / "text_features"
        for category in categories:
            category_records = [
                row for (current_category, split), rows in groups.items()
                if current_category == category
                for row in rows
            ]
            if not category_records:
                continue
            text_features = _category_text_features(encoder, category_records[0].class_name)
            text_path = text_root / f"{category}.pt"
            if text_path.exists():
                saved_text = torch.load(text_path, map_location="cpu", weights_only=False)
                if saved_text["class_name"] != text_features["class_name"]:
                    raise ValueError(f"Cached prompt data differ for category {category}")
            else:
                _atomic_torch_save(text_features, text_path)
            for split in ("train", "test"):
                split_records = groups.get((category, split), [])
                if not split_records:
                    continue
                category_dir = dataset_root / split / category
                saved = _save_category_split(
                    split_records, category_dir, encoder, text_features,
                    args.batch_size, args.resume,
                )
                if saved:
                    print(f"  {category}/{split}: cached {saved}")
        _atomic_json_save(signature, run_file)

