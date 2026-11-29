"""Build reproducible Real-IAD few-shot references and test-stream indices."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATTERN = re.compile(r"^S\d+$")
VIEW_PATTERN = re.compile(r"_C([1-5])_")

SEQUENCE_FIELDS = [
    "seed",
    "category",
    "frame_index",
    "label",
    "anomaly_class",
    "image_path",
    "mask_path",
    "sample_id",
    "sample_group",
    "view",
    "mask_area_fraction",
    "retained_challenge",
]
REFERENCE_FIELDS = [
    "seed",
    "category",
    "reference_role",
    "shot_index",
    "anomaly_class",
    "image_path",
    "sample_id",
    "sample_group",
    "view",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_rng(seed: int, category: str, purpose: str) -> random.Random:
    material = f"{seed}:{category}:{purpose}".encode("utf-8")
    derived_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(derived_seed)


def _sample_id(image_path: str) -> str:
    for component in PurePosixPath(image_path).parts:
        if SAMPLE_PATTERN.fullmatch(component):
            return component
    raise ValueError(f"No S-number physical-item identifier in {image_path!r}")


def _sample_group(image_path: str) -> str:
    parts = PurePosixPath(image_path).parts
    for index, component in enumerate(parts):
        if SAMPLE_PATTERN.fullmatch(component):
            return PurePosixPath(*parts[: index + 1]).as_posix()
    raise ValueError(f"No S-number physical-item identifier in {image_path!r}")


def _view_id(image_path: str) -> str:
    match = VIEW_PATTERN.search(PurePosixPath(image_path).name)
    if not match:
        raise ValueError(f"No C1-C5 view identifier in {image_path!r}")
    return f"C{match.group(1)}"


def _repository_path(data_root: str, category: str, relative_path: str) -> str:
    return (PurePosixPath(data_root) / category / relative_path).as_posix()


def _absolute_dataset_path(data_root: Path, category: str, relative_path: str) -> Path:
    return data_root / category / PurePosixPath(relative_path)


def _read_mask_area(path: Path) -> float:
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"))
    return float(np.count_nonzero(mask > 0) / mask.size)


def _load_category(
    category: str,
    annotation_path: Path,
    data_root: Path,
    repository_data_root: str,
) -> dict[str, list[dict[str, Any]]]:
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    normal_class = annotation.get("meta", {}).get("normal_class", "OK")
    loaded: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}

    for split in loaded:
        for source_row in annotation.get(split, []):
            image_relative = PurePosixPath(source_row["image_path"]).as_posix()
            image_path = _absolute_dataset_path(data_root, category, image_relative)
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing Real-IAD image: {image_path}")

            source_mask = source_row.get("mask_path") or ""
            mask_relative = PurePosixPath(source_mask).as_posix() if source_mask else ""
            mask_path = _absolute_dataset_path(data_root, category, mask_relative) if mask_relative else None
            label = int(source_row["anomaly_class"] != normal_class)
            if label and (mask_path is None or not mask_path.is_file()):
                raise FileNotFoundError(
                    f"Missing ground-truth mask for defective row: {category}/{image_relative}"
                )

            loaded[split].append(
                {
                    "category": category,
                    "split": split,
                    "label": label,
                    "anomaly_class": source_row["anomaly_class"],
                    "image_relative": image_relative,
                    "mask_relative": mask_relative,
                    "image_path": _repository_path(repository_data_root, category, image_relative),
                    "mask_path": (
                        _repository_path(repository_data_root, category, mask_relative)
                        if mask_relative
                        else ""
                    ),
                    "sample_id": _sample_id(image_relative),
                    "sample_group": _sample_group(image_relative),
                    "view": _view_id(image_relative),
                    "absolute_image_path": image_path,
                    "absolute_mask_path": mask_path,
                }
            )

    return loaded


def _group_complete_normal_items(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["label"] == 0:
            groups[row["sample_id"]].append(row)

    complete: dict[str, list[dict[str, Any]]] = {}
    expected_views = {f"C{index}" for index in range(1, 6)}
    for sample_id, items in groups.items():
        views = {item["view"] for item in items}
        if len(items) != 5 or views != expected_views:
            raise ValueError(
                f"Expected exactly one normal image for each C1-C5 view in {sample_id}, "
                f"found {len(items)} images and views {sorted(views)}"
            )
        complete[sample_id] = sorted(items, key=lambda item: item["view"])
    return complete


def _validate_challenge_rows(
    category: str,
    data: dict[str, list[dict[str, Any]]],
    challenge_relative: str,
    minimum_area: float,
) -> dict[str, Any]:
    candidates = [
        row
        for row in data["test"]
        if row["image_relative"] == challenge_relative and row["label"] == 1
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one defective test image for retained challenge case "
            f"{category}/{challenge_relative}, found {len(candidates)}"
        )
    row = candidates[0]
    area = row.get("mask_area_fraction")
    if area is None:
        area = _read_mask_area(row["absolute_mask_path"])
    if area < minimum_area:
        raise ValueError(
            f"Retained challenge mask area is {area:.6f}, below {minimum_area:.2%}: "
            f"{category}/{challenge_relative}"
        )
    row["mask_area_fraction"] = area
    return row


def _audit_test_masks(
    rows: list[dict[str, Any]],
    area_threshold: float,
) -> dict[str, Any]:
    defective_rows = [row for row in rows if row["label"] == 1]
    areas = []
    for row in defective_rows:
        area = _read_mask_area(row["absolute_mask_path"])
        row["mask_area_fraction"] = area
        areas.append(area)

    quantiles = np.quantile(areas, [0.5, 0.9, 0.95, 0.99, 1.0])
    return {
        "defect_images_with_masks": len(areas),
        "mask_area_fraction_definition": "count(mask grayscale > 0) / number of pixels",
        "quantiles": {
            "q50": round(float(quantiles[0]), 8),
            "q90": round(float(quantiles[1]), 8),
            "q95": round(float(quantiles[2]), 8),
            "q99": round(float(quantiles[3]), 8),
            "max": round(float(quantiles[4]), 8),
        },
        "images_at_or_above_threshold": sum(area >= area_threshold for area in areas),
        "area_threshold": area_threshold,
    }


def _build_references(
    seed: int,
    category: str,
    normal_items: dict[str, list[dict[str, Any]]],
    reserved_sample_ids: set[str],
    view_count: int,
    calibration_image_count: int,
) -> tuple[list[dict[str, Any]], set[str], dict[str, Any]]:
    available_ids = sorted(set(normal_items) - reserved_sample_ids)
    required_items = 1 + calibration_image_count
    if len(available_ids) < required_items:
        raise ValueError(
            f"{category} has only {len(available_ids)} eligible train-normal items, "
            f"needs {required_items}"
        )

    prototype_rng = _stable_rng(seed, category, "prototype")
    prototype_sample_id = prototype_rng.choice(available_ids)
    prototype_views = sorted(
        prototype_rng.sample([f"C{index}" for index in range(1, 6)], view_count)
    )
    prototype_rows = [
        row
        for row in normal_items[prototype_sample_id]
        if row["view"] in prototype_views
    ]

    calibration_rng = _stable_rng(seed, category, "calibration")
    calibration_candidates = [sample_id for sample_id in available_ids if sample_id != prototype_sample_id]
    calibration_sample_ids = sorted(
        calibration_rng.sample(calibration_candidates, calibration_image_count)
    )
    camera_ids = [f"C{index}" for index in range(1, 6)]
    if calibration_image_count % len(camera_ids):
        raise ValueError(
            f"{category} calibration image count must divide evenly across C1-C5"
        )
    view_assignments = camera_ids * (calibration_image_count // len(camera_ids))
    calibration_rng.shuffle(view_assignments)
    calibration_rows = []
    for sample_id, view in zip(calibration_sample_ids, view_assignments, strict=True):
        calibration_rows.append(
            next(row for row in normal_items[sample_id] if row["view"] == view)
        )

    reference_rows: list[dict[str, Any]] = []
    for shot_index, row in enumerate(prototype_rows, start=1):
        reference_rows.append(
            {
                "seed": seed,
                "category": category,
                "reference_role": "prototype",
                "shot_index": shot_index,
                "anomaly_class": row["anomaly_class"],
                "image_path": row["image_path"],
                "sample_id": row["sample_id"],
                "sample_group": row["sample_group"],
                "view": row["view"],
            }
        )

    for shot_index, row in enumerate(calibration_rows, start=1):
        reference_rows.append(
            {
                "seed": seed,
                "category": category,
                "reference_role": "cold_start_calibration",
                "shot_index": shot_index,
                "anomaly_class": row["anomaly_class"],
                "image_path": row["image_path"],
                "sample_id": row["sample_id"],
                "sample_group": row["sample_group"],
                "view": row["view"],
            }
        )

    reference_sample_ids = {prototype_sample_id, *calibration_sample_ids}
    if len(prototype_rows) != view_count or len(calibration_rows) != calibration_image_count:
        raise ValueError(f"Reference counts are inconsistent for {category}, seed {seed}")
    if {row["sample_id"] for row in prototype_rows} & {
        row["sample_id"] for row in calibration_rows
    }:
        raise ValueError(f"Prototype and calibration items overlap for {category}, seed {seed}")

    summary = {
        "prototype_sample_id": prototype_sample_id,
        "prototype_views": prototype_views,
        "calibration_sample_ids": calibration_sample_ids,
        "calibration_views": [row["view"] for row in calibration_rows],
    }
    return reference_rows, reference_sample_ids, summary


def _build_sequence(
    seed: int,
    category: str,
    test_rows: list[dict[str, Any]],
    excluded_sample_ids: set[str],
    challenge_rows: list[dict[str, Any]],
    normal_count: int,
    defect_count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible = [row for row in test_rows if row["sample_id"] not in excluded_sample_ids]
    normal_rows = [row for row in eligible if row["label"] == 0]
    defect_rows = [row for row in eligible if row["label"] == 1]
    challenge_paths = {row["image_relative"] for row in challenge_rows}

    if len(normal_rows) < normal_count:
        raise ValueError(
            f"{category}, seed {seed} has {len(normal_rows)} eligible normal test images, "
            f"needs {normal_count} after reference-item exclusion"
        )
    if len(challenge_paths) > defect_count:
        raise ValueError(f"More retained challenge images than defect frames for {category}")

    challenge_by_path = {row["image_relative"]: row for row in challenge_rows}
    eligible_challenges = [
        row for row in defect_rows if row["image_relative"] in challenge_paths
    ]
    if len(eligible_challenges) != len(challenge_rows):
        missing = sorted(challenge_paths - {row["image_relative"] for row in eligible_challenges})
        raise ValueError(
            f"Retained challenge images overlap a reference item in {category}, seed {seed}: {missing}"
        )

    remaining_defects = [row for row in defect_rows if row["image_relative"] not in challenge_paths]
    random_defect_count = defect_count - len(eligible_challenges)
    if len(remaining_defects) < random_defect_count:
        raise ValueError(
            f"{category}, seed {seed} has {len(remaining_defects)} eligible defect images, "
            f"needs {random_defect_count} in addition to retained challenge images"
        )

    rng = _stable_rng(seed, category, "test-stream")
    selected_normals = rng.sample(normal_rows, normal_count)
    selected_defects = eligible_challenges + rng.sample(remaining_defects, random_defect_count)
    selected_rows = selected_normals + selected_defects
    rng.shuffle(selected_rows)

    sequence_rows: list[dict[str, Any]] = []
    for frame_index, row in enumerate(selected_rows):
        area = row.get("mask_area_fraction")
        if row["label"] and area is None:
            area = _read_mask_area(row["absolute_mask_path"])
        sequence_rows.append(
            {
                "seed": seed,
                "category": category,
                "frame_index": frame_index,
                "label": row["label"],
                "anomaly_class": row["anomaly_class"],
                "image_path": row["image_path"],
                "mask_path": row["mask_path"],
                "sample_id": row["sample_id"],
                "sample_group": row["sample_group"],
                "view": row["view"],
                "mask_area_fraction": "" if area is None else f"{area:.8f}",
                "retained_challenge": int(row["image_relative"] in challenge_paths),
            }
        )

    if len(sequence_rows) != normal_count + defect_count:
        raise ValueError(f"Incorrect stream length for {category}, seed {seed}")
    if sum(row["label"] == 0 for row in sequence_rows) != normal_count:
        raise ValueError(f"Incorrect normal-frame count for {category}, seed {seed}")
    if sum(row["label"] == 1 for row in sequence_rows) != defect_count:
        raise ValueError(f"Incorrect defect-frame count for {category}, seed {seed}")

    summary = {
        "frames": len(sequence_rows),
        "normal_frames": normal_count,
        "defect_frames": defect_count,
        "eligible_normal_images_after_reference_exclusion": len(normal_rows),
        "eligible_defect_images_after_reference_exclusion": len(defect_rows),
        "retained_challenge_images": sorted(challenge_paths),
        "excluded_reference_sample_ids": sorted(excluded_sample_ids),
    }
    return sequence_rows, summary


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(config_path: Path) -> Path:
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root_setting = config["data_root"]
    data_root = (PROJECT_ROOT / data_root_setting).resolve()
    annotation_root = data_root / "realiad_jsons"
    if not annotation_root.is_dir():
        raise FileNotFoundError(f"Real-IAD annotation directory not found: {annotation_root}")

    stream_settings = config["test_stream"]
    prototype_settings = config["prototype"]
    calibration_settings = config["cold_start_calibration"]
    expected_normal = int(stream_settings["normal_frames"])
    expected_defect = int(stream_settings["defect_frames"])
    if expected_normal + expected_defect != int(stream_settings["length"]):
        raise ValueError("Configured normal and defect counts must sum to the stream length")

    sequence_rows: list[dict[str, Any]] = []
    prototype_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    category_manifest: dict[str, Any] = {}
    source_hashes: dict[str, str] = {}

    for category, category_config in config["categories"].items():
        annotation_path = annotation_root / f"{category}.json"
        source_hashes[category] = _sha256(annotation_path)
        data = _load_category(category, annotation_path, data_root, data_root_setting)
        train_normal_items = _group_complete_normal_items(data["train"])
        mask_area_audit = _audit_test_masks(
            data["test"], float(stream_settings["mask_area_threshold"])
        )
        test_normal_count = sum(row["label"] == 0 for row in data["test"])
        test_defect_count = sum(row["label"] == 1 for row in data["test"])

        challenge_relative = stream_settings["retained_challenge_images"].get(category)
        challenge_rows: list[dict[str, Any]] = []
        challenge_sample_ids: set[str] = set()
        if challenge_relative:
            challenge = _validate_challenge_rows(
                category,
                data,
                challenge_relative,
                float(stream_settings["mask_area_threshold"]),
            )
            challenge_rows.append(challenge)
            challenge_sample_ids.add(challenge["sample_id"])

        seed_summaries: dict[str, Any] = {}
        for seed in config["seeds"]:
            refs, reference_sample_ids, reference_summary = _build_references(
                seed=int(seed),
                category=category,
                normal_items=train_normal_items,
                reserved_sample_ids=challenge_sample_ids,
                view_count=int(prototype_settings["shots_per_category"]),
                calibration_image_count=int(calibration_settings["image_count_per_category"]),
            )
            prototype_rows.extend(
                row for row in refs if row["reference_role"] == "prototype"
            )
            calibration_rows.extend(
                row for row in refs if row["reference_role"] == "cold_start_calibration"
            )

            seq, sequence_summary = _build_sequence(
                seed=int(seed),
                category=category,
                test_rows=data["test"],
                excluded_sample_ids=reference_sample_ids,
                challenge_rows=challenge_rows,
                normal_count=expected_normal,
                defect_count=expected_defect,
            )
            sequence_rows.extend(seq)
            seed_summaries[str(seed)] = {
                **reference_summary,
                **sequence_summary,
            }

        category_manifest[category] = {
            "dimensions": category_config["dimensions"],
            "rationale": category_config["rationale"],
            "official_test_normal_images": test_normal_count,
            "official_test_defect_images": test_defect_count,
            "test_mask_area_audit": mask_area_audit,
            "challenge_mask_areas": {
                row["image_relative"]: round(row["mask_area_fraction"], 8)
                for row in challenge_rows
            },
            "challenge_item_ids_reserved_from_references": sorted(challenge_sample_ids),
            "seeds": seed_summaries,
        }

    output_dir = (PROJECT_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / config["index_files"]["sequence"], SEQUENCE_FIELDS, sequence_rows)
    _write_csv(output_dir / config["index_files"]["prototype"], REFERENCE_FIELDS, prototype_rows)
    _write_csv(output_dir / config["index_files"]["calibration"], REFERENCE_FIELDS, calibration_rows)

    file_hashes = {
        key: _sha256(output_dir / config["index_files"][key])
        for key in ("sequence", "prototype", "calibration")
    }
    manifest = {
        "experiment_name": config["experiment_name"],
        "config_file": config_path.relative_to(PROJECT_ROOT).as_posix(),
        "config_sha256": _sha256(config_path),
        "dataset": config["dataset"],
        "data_root": data_root_setting,
        "random_generator": "Python random.Random with SHA-256-derived per-purpose seeds",
        "python_version": platform.python_version(),
        "seeds": config["seeds"],
        "prototype": config["prototype"],
        "cold_start_calibration": config["cold_start_calibration"],
        "test_stream": config["test_stream"],
        "source_annotation_sha256": source_hashes,
        "index_sha256": file_hashes,
        "total_sequence_rows": len(sequence_rows),
        "categories": category_manifest,
    }
    manifest_path = output_dir / config["index_files"]["manifest"]
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "realiad_fewshot_stream.yaml",
    )
    args = parser.parse_args()
    output_dir = build(args.config)
    print(f"Wrote Real-IAD experiment indices to {output_dir}")


if __name__ == "__main__":
    main()
