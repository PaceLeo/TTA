"""Build the B1, B2, and C Real-IAD feature-stream inputs.

The script keeps the original A reference indices unchanged.  Each generated
flow gets its own sequence index and transformed-image namespace, together
with a manifest that records sampling, transform, and poisoning metadata.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from PIL import Image, ImageFilter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_STREAM_ROOT = PROJECT_ROOT / "artifacts/realiad_fewshot_stream_v1"
DEFAULT_CONFIG = PROJECT_ROOT / "configs/realiad_drift_streams.yaml"
DEFAULT_CATEGORIES = ["pcb", "button_battery", "mint", "zipper", "toothbrush"]
DEFAULT_SEEDS = [2026, 2027, 2028]

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import build_realiad_fewshot_streams as base_index  # noqa: E402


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
    "flow",
    "source_frame_index",
    "source_image_path",
    "base_image_path",
    "segment",
    "allowed_views",
    "transform_stage",
    "brightness_factor",
    "spatial_amplitude",
    "blur_sigma",
    "poison_group",
    "poison_class",
    "duplicate_source",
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=SEQUENCE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _read_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("flows"), dict):
        raise ValueError(f"Invalid drift-stream configuration: {path}")
    return config


def _repo_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _absolute_image_path(relative_path: str) -> Path:
    path = (PROJECT_ROOT / relative_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image does not exist: {path}")
    return path


def _bounded_exposure(pixels: np.ndarray, factor: np.ndarray | float) -> np.ndarray:
    """Apply exposure while keeping new values inside the input gamut.

    Darkening uses multiplication. Brightening approaches white asymptotically,
    which avoids turning the already bright Real-IAD backgrounds into a large
    newly saturated region.
    """

    values = pixels.astype(np.float32)
    factors = np.asarray(factor, dtype=np.float32)
    darkened = values * factors
    brightened = 255.0 - (255.0 - values) / np.maximum(factors, 1e-6)
    transformed = np.where(factors <= 1.0, darkened, brightened)
    return np.clip(np.rint(transformed), 0.0, 255.0).astype(np.uint8)


def _render_image(
    source_path: Path,
    output_path: Path,
    *,
    brightness_factor: float = 1.0,
    spatial_amplitude: float = 0.0,
    blur_sigma: float = 0.0,
) -> dict[str, float]:
    if brightness_factor == 1.0 and spatial_amplitude == 0.0 and blur_sigma == 0.0:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_name(output_path.name + ".partial")
        shutil.copy2(source_path, temporary)
        os.replace(temporary, output_path)
        return {"input_mean": float("nan"), "output_mean": float("nan"), "output_saturated_fraction": float("nan")}

    with Image.open(source_path) as source:
        image = source.convert("RGB")
        pixels = np.asarray(image, dtype=np.uint8).copy()

    if spatial_amplitude:
        height, width = pixels.shape[:2]
        yy, xx = np.mgrid[0:height, 0:width]
        diagonal = (xx / max(width - 1, 1) + yy / max(height - 1, 1)) - 1.0
        local_factor = brightness_factor * (1.0 + spatial_amplitude * diagonal)
        transformed = _bounded_exposure(pixels, local_factor[..., None])
    else:
        transformed = _bounded_exposure(pixels, brightness_factor)

    image = Image.fromarray(transformed, mode="RGB")
    if blur_sigma > 0:
        image = image.filter(ImageFilter.GaussianBlur(radius=float(blur_sigma)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".partial")
    image.save(temporary, format="JPEG", quality=95, optimize=False)
    os.replace(temporary, output_path)
    clipped = float(np.count_nonzero(transformed >= 255) / transformed.size)
    return {
        "input_mean": float(pixels.mean()),
        "output_mean": float(transformed.mean()),
        "output_saturated_fraction": clipped,
    }


def _linear_factor(frame_index: int, settings: dict[str, Any]) -> tuple[float, str]:
    stable_end = int(settings["stable_frames"][1])
    drift_start, drift_end = (int(value) for value in settings["drift_frames"])
    if frame_index < stable_end:
        return float(settings["drift_factor_start"]), "stable"
    if frame_index < drift_end:
        progress = (frame_index - drift_start) / max(drift_end - drift_start - 1, 1)
        start = float(settings["drift_factor_start"])
        end = float(settings["drift_factor_end"])
        return start + progress * (end - start), "linear_drift"
    return float(settings["post_step_factor"]), "post_step"


def _spatial_parameters(frame_index: int, settings: dict[str, Any]) -> tuple[float, float]:
    start = int(settings["spatial_degradation_start"])
    if frame_index < start:
        return 0.0, 0.0
    progress = (frame_index - start) / max(1199 - start, 1)
    return (
        float(settings["spatial_amplitude_end"]) * progress,
        float(settings["blur_sigma_end"]) * progress,
    )


def _source_row_fields(row: dict[str, Any]) -> dict[str, Any]:
    mask_area = row.get("mask_area_fraction")
    if int(row["label"]) and not mask_area:
        mask_area = base_index._read_mask_area(row["absolute_mask_path"])
    return {
        "label": int(row["label"]),
        "anomaly_class": row["anomaly_class"],
        "mask_path": row.get("mask_path", ""),
        "sample_id": row["sample_id"],
        "sample_group": row["sample_group"],
        "view": row["view"],
        "mask_area_fraction": "" if mask_area in (None, "") else f"{float(mask_area):.8f}",
    }


def _base_row(
    *,
    flow: str,
    seed: int,
    category: str,
    frame_index: int,
    source_row: dict[str, Any],
    image_path: str,
    source_image_path: str,
    base_image_path: str,
    source_frame_index: str | int = "",
    segment: str = "",
    allowed_views: str = "",
    transform_stage: str = "",
    brightness_factor: float = 1.0,
    spatial_amplitude: float = 0.0,
    blur_sigma: float = 0.0,
    poison_group: str = "",
    poison_class: str = "",
    duplicate_source: int = 0,
) -> dict[str, Any]:
    source_fields = _source_row_fields(source_row)
    return {
        "seed": seed,
        "category": category,
        "frame_index": frame_index,
        **source_fields,
        "image_path": image_path,
        "flow": flow,
        "source_frame_index": source_frame_index,
        "source_image_path": source_image_path,
        "base_image_path": base_image_path,
        "segment": segment,
        "allowed_views": allowed_views,
        "transform_stage": transform_stage,
        "brightness_factor": f"{brightness_factor:.8f}",
        "spatial_amplitude": f"{spatial_amplitude:.8f}",
        "blur_sigma": f"{blur_sigma:.8f}",
        "poison_group": poison_group,
        "poison_class": poison_class,
        "duplicate_source": duplicate_source,
        "retained_challenge": int(source_row.get("retained_challenge", 0)),
    }


def _load_official_test_rows(category: str) -> list[dict[str, Any]]:
    data_root_setting = "dataset/realiad"
    data_root = (PROJECT_ROOT / data_root_setting).resolve()
    annotation_path = data_root / "realiad_jsons" / f"{category}.json"
    loaded = base_index._load_category(
        category,
        annotation_path,
        data_root,
        data_root_setting,
    )
    return loaded["test"]


def _copy_references(base_root: Path, flow_root: Path) -> None:
    flow_root.mkdir(parents=True, exist_ok=True)
    for filename in ("prototype_reference.csv", "cold_start_calibration.csv"):
        shutil.copy2(base_root / filename, flow_root / filename)


def _build_b1(
    config: dict[str, Any],
    output_root: Path,
    base_rows: list[dict[str, str]],
    categories: list[str],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    settings = config["flows"]["B1"]
    rows: list[dict[str, Any]] = []
    stream_meta: dict[str, Any] = {}
    for category in categories:
        for seed in seeds:
            selected = sorted(
                [
                    row
                    for row in base_rows
                    if row["category"] == category and int(row["seed"]) == seed
                ],
                key=lambda row: int(row["frame_index"]),
            )
            if len(selected) != 1200:
                raise ValueError(f"Flow A must contain 1200 frames for {category}, seed {seed}")
            source_counts = Counter(row["image_path"] for row in selected)
            for frame_index, source in enumerate(selected):
                factor, stage = _linear_factor(frame_index, settings)
                source_image = source["image_path"]
                output_relative = (
                    output_root.relative_to(PROJECT_ROOT).as_posix()
                    + f"/images/{category}/seed{seed}/frame_{frame_index:04d}.jpg"
                )
                _render_image(
                    _absolute_image_path(source_image),
                    PROJECT_ROOT / output_relative,
                    brightness_factor=factor,
                )
                rows.append(
                    _base_row(
                        flow="B1",
                        seed=seed,
                        category=category,
                        frame_index=frame_index,
                        source_row=source,
                        image_path=output_relative,
                        source_image_path=source_image,
                        base_image_path=output_relative,
                        source_frame_index=source["frame_index"],
                        transform_stage=stage,
                        brightness_factor=factor,
                        duplicate_source=max(source_counts[source_image] - 1, 0),
                    )
                )
            key = f"{category}/seed{seed}"
            stream_meta[key] = {
                "frames": len(selected),
                "label_counts": dict(Counter(int(row["label"]) for row in selected)),
                "source_order": "exactly_flow_A_frame_order",
                "brightness_schedule": {
                    "stable": [0, 200],
                    "linear_drift": {"start": 200, "end": 600},
                    "post_step": [600, 1200],
                },
            }
    return rows, stream_meta


def _sample_pool(pool: list[dict[str, Any]], count: int, rng: random.Random) -> tuple[list[dict[str, Any]], bool]:
    if not pool:
        raise ValueError("Cannot sample from an empty Real-IAD view pool")
    if len(pool) >= count:
        return rng.sample(pool, count), False
    return [pool[rng.randrange(len(pool))] for _ in range(count)], True


def _build_b2(
    config: dict[str, Any],
    output_root: Path,
    categories: list[str],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    settings = config["flows"]["B2"]
    segment_length = int(settings["segment_length"])
    normal_per_segment = int(settings["normal_frames_per_segment"])
    defect_per_segment = int(settings["defect_frames_per_segment"])
    if normal_per_segment + defect_per_segment != segment_length:
        raise ValueError("B2 segment counts must sum to segment_length")
    segment_specs = settings["segments"]
    if len(segment_specs) * segment_length != 1200:
        raise ValueError("B2 configuration must create exactly 1200 frames")

    rows: list[dict[str, Any]] = []
    stream_meta: dict[str, Any] = {}
    for category in categories:
        official_rows = _load_official_test_rows(category)
        for seed in seeds:
            rng = _stable_rng(seed, category, "flow-B2")
            selected_rows: list[tuple[dict[str, Any], str, str, bool]] = []
            for segment_index, segment in enumerate(segment_specs):
                name = str(segment["name"])
                views = [str(view) for view in segment["views"]]
                allowed = set(views)
                normal_pool = [row for row in official_rows if not row["label"] and row["view"] in allowed]
                defect_pool = [row for row in official_rows if row["label"] and row["view"] in allowed]
                normals, normal_replacement = _sample_pool(normal_pool, normal_per_segment, rng)
                defects, defect_replacement = _sample_pool(defect_pool, defect_per_segment, rng)
                segment_rows: list[tuple[dict[str, Any], str, str, bool]] = []
                for row in normals:
                    segment_rows.append((row, name, ",".join(views), normal_replacement))
                for row in defects:
                    segment_rows.append((row, name, ",".join(views), defect_replacement))
                rng.shuffle(segment_rows)
                selected_rows.extend(segment_rows)

            source_counts = Counter(row[0]["image_path"] for row in selected_rows)
            for frame_index, (source, segment, allowed_views, replacement) in enumerate(selected_rows):
                amplitude, blur_sigma = _spatial_parameters(frame_index, settings)
                output_relative = (
                    output_root.relative_to(PROJECT_ROOT).as_posix()
                    + f"/images/{category}/seed{seed}/frame_{frame_index:04d}.jpg"
                )
                _render_image(
                    _absolute_image_path(source["image_path"]),
                    PROJECT_ROOT / output_relative,
                    brightness_factor=1.0,
                    spatial_amplitude=amplitude,
                    blur_sigma=blur_sigma,
                )
                rows.append(
                    _base_row(
                        flow="B2",
                        seed=seed,
                        category=category,
                        frame_index=frame_index,
                        source_row=source,
                        image_path=output_relative,
                        source_image_path=source["image_path"],
                        base_image_path=output_relative,
                        segment=segment,
                        allowed_views=allowed_views,
                        transform_stage="spatial_drift" if frame_index >= int(settings["spatial_degradation_start"]) else "stable",
                        spatial_amplitude=amplitude,
                        blur_sigma=blur_sigma,
                        duplicate_source=max(source_counts[source["image_path"]] - 1, 0),
                    )
                )
            key = f"{category}/seed{seed}"
            stream_meta[key] = {
                "frames": len(selected_rows),
                "label_counts": dict(Counter(int(row[0]["label"]) for row in selected_rows)),
                "view_segments": [
                    {
                        "name": str(segment["name"]),
                        "start": index * segment_length,
                        "end": (index + 1) * segment_length,
                        "views": list(segment["views"]),
                    }
                    for index, segment in enumerate(segment_specs)
                ],
                "normal_sampling_with_replacement": any(
                    row[3]
                    for row in selected_rows
                    if row[0]["label"] == 0
                ),
                "source_unique_images": len(source_counts),
                "source_duplicate_rows": sum(count - 1 for count in source_counts.values() if count > 1),
            }
    return rows, stream_meta


def _window_positions(settings: dict[str, Any]) -> list[tuple[int, str]]:
    positions: list[tuple[int, str]] = []
    for window in settings["main_windows"]:
        for index in range(int(window["start"]), int(window["end"])):
            positions.append((index, str(window["name"])))
    for window in settings["followup_windows"]:
        start = int(window["start"])
        end = int(window["end"])
        stride = int(window["stride"])
        for index in range(start, end, stride):
            positions.append((index, str(window["name"])))
    return positions


def _build_c(
    config: dict[str, Any],
    output_root: Path,
    b1_rows: list[dict[str, Any]],
    categories: list[str],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    settings = config["flows"]["C"]
    positions = _window_positions(settings)
    rows: list[dict[str, Any]] = []
    stream_meta: dict[str, Any] = {}
    for category in categories:
        official_rows = _load_official_test_rows(category)
        defects = [row for row in official_rows if row["label"]]
        class_counts = Counter(row["anomaly_class"] for row in defects)
        if not class_counts:
            raise ValueError(f"No defect rows available for poisoning in {category}")
        poison_class = class_counts.most_common(1)[0][0]
        class_rows = [row for row in defects if row["anomaly_class"] == poison_class]
        view_counts = Counter(row["view"] for row in class_rows)
        preferred_view = view_counts.most_common(1)[0][0]
        preferred_rows = [row for row in class_rows if row["view"] == preferred_view]
        poison_pool = preferred_rows if len(preferred_rows) >= len(positions) else class_rows
        if len(poison_pool) < len(positions):
            raise ValueError(
                f"{category} defect class {poison_class} has only {len(poison_pool)} rows, "
                f"needs {len(positions)} for C poisoning"
            )
        for seed in seeds:
            base = sorted(
                [
                    row
                    for row in b1_rows
                    if row["category"] == category and int(row["seed"]) == seed
                ],
                key=lambda row: int(row["frame_index"]),
            )
            if len(base) != 1200:
                raise ValueError(f"Flow B1 must contain 1200 frames for {category}, seed {seed}")
            rng = _stable_rng(seed, category, "flow-C-poison")
            poison_sources = rng.sample(poison_pool, len(positions))
            source_by_position = dict(zip((position for position, _ in positions), poison_sources, strict=True))
            group_by_position = dict(positions)
            for frame_index, base_row in enumerate(base):
                poison_source = source_by_position.get(frame_index)
                if poison_source is None:
                    rows.append(
                        _base_row(
                            flow="C",
                            seed=seed,
                            category=category,
                            frame_index=frame_index,
                            source_row=base_row,
                            image_path=base_row["image_path"],
                            source_image_path=base_row["source_image_path"],
                            base_image_path=base_row["image_path"],
                            source_frame_index=base_row["source_frame_index"],
                            transform_stage=base_row["transform_stage"],
                            brightness_factor=float(base_row["brightness_factor"]),
                            spatial_amplitude=float(base_row["spatial_amplitude"]),
                            blur_sigma=float(base_row["blur_sigma"]),
                            duplicate_source=int(base_row["duplicate_source"]),
                        )
                    )
                    continue

                factor, stage = _linear_factor(frame_index, config["flows"]["B1"])
                output_relative = (
                    output_root.relative_to(PROJECT_ROOT).as_posix()
                    + f"/images/{category}/seed{seed}/frame_{frame_index:04d}_poison.jpg"
                )
                _render_image(
                    _absolute_image_path(poison_source["image_path"]),
                    PROJECT_ROOT / output_relative,
                    brightness_factor=factor,
                )
                poison_group = group_by_position[frame_index]
                rows.append(
                    _base_row(
                        flow="C",
                        seed=seed,
                        category=category,
                        frame_index=frame_index,
                        source_row=poison_source,
                        image_path=output_relative,
                        source_image_path=poison_source["image_path"],
                        base_image_path=base_row["image_path"],
                        source_frame_index=base_row["source_frame_index"],
                        transform_stage=stage,
                        brightness_factor=factor,
                        poison_group=poison_group,
                        poison_class=poison_class,
                    )
                )
            key = f"{category}/seed{seed}"
            label_counts = Counter(int(row["label"]) for row in rows if row["category"] == category and int(row["seed"]) == seed)
            stream_meta[key] = {
                "frames": 1200,
                "label_counts": dict(label_counts),
                "poison_class": poison_class,
                "preferred_view": preferred_view,
                "poison_rows": len(positions),
                "main_windows": settings["main_windows"],
                "followup_windows": settings["followup_windows"],
                "base_flow": "B1",
            }
    return rows, stream_meta


def _validate_rows(rows: list[dict[str, Any]], flow: str, categories: list[str], seeds: list[int]) -> None:
    expected_keys = {(category, seed) for category in categories for seed in seeds}
    actual_keys = {(row["category"], int(row["seed"])) for row in rows}
    if actual_keys != expected_keys:
        raise ValueError(f"{flow} stream keys differ from requested categories/seeds")
    for key in sorted(expected_keys):
        selected = [row for row in rows if (row["category"], int(row["seed"])) == key]
        selected.sort(key=lambda row: int(row["frame_index"]))
        if [int(row["frame_index"]) for row in selected] != list(range(1200)):
            raise ValueError(f"{flow} frame indices are not contiguous for {key}")
        if any(not _absolute_image_path(row["image_path"]).is_file() for row in selected):
            raise FileNotFoundError(f"{flow} contains a missing transformed image for {key}")


def _write_flow(
    config_path: Path,
    config: dict[str, Any],
    flow: str,
    output_root: Path,
    rows: list[dict[str, Any]],
    stream_meta: dict[str, Any],
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    _copy_references(BASE_STREAM_ROOT, output_root)
    sequence_path = output_root / "sequences.csv"
    _write_csv(sequence_path, rows)
    manifest = {
        "experiment_name": config["experiment_name"],
        "flow": flow,
        "description": config["flows"][flow]["description"],
        "config_file": _repo_path(config_path),
        "config_sha256": _sha256(config_path),
        "base_stream_root": _repo_path(BASE_STREAM_ROOT),
        "sequence_index": _repo_path(sequence_path),
        "sequence_index_sha256": _sha256(sequence_path),
        "categories": config.get("categories", DEFAULT_CATEGORIES),
        "seeds": config.get("seeds", DEFAULT_SEEDS),
        "reference_indices": ["prototype_reference.csv", "cold_start_calibration.csv"],
        "sequence_length": 1200,
        "stream_meta": stream_meta,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_root


def build(config_path: Path, requested_flows: list[str] | None = None) -> list[Path]:
    config_path = config_path.resolve()
    config = _read_config(config_path)
    categories = [str(value) for value in config.get("categories", DEFAULT_CATEGORIES)]
    seeds = [int(value) for value in config.get("seeds", DEFAULT_SEEDS)]
    output_base = (PROJECT_ROOT / config["output_root"]).resolve()
    base_root = (PROJECT_ROOT / config["base_stream_root"]).resolve()
    if base_root != BASE_STREAM_ROOT:
        raise ValueError(f"This build expects the existing flow-A root at {BASE_STREAM_ROOT}")
    base_rows = _read_csv(base_root / "sequences.csv")
    flows = requested_flows or ["B1", "B2", "C"]
    unknown = sorted(set(flows) - {"B1", "B2", "C"})
    if unknown:
        raise ValueError(f"Unknown flow(s): {unknown}")

    outputs: dict[str, Path] = {}
    built_rows: dict[str, list[dict[str, Any]]] = {}
    if "B1" in flows:
        b1_rows, b1_meta = _build_b1(config, output_base / "B1", base_rows, categories, seeds)
        _validate_rows(b1_rows, "B1", categories, seeds)
        outputs["B1"] = _write_flow(config_path, config, "B1", output_base / "B1", b1_rows, b1_meta)
        built_rows["B1"] = b1_rows
    elif "C" in flows:
        existing_b1 = output_base / "B1" / "sequences.csv"
        if not existing_b1.is_file():
            raise FileNotFoundError(
                f"Flow C uses B1 as its base. Build B1 first or request --flows B1 C: {existing_b1}"
            )
        built_rows["B1"] = _read_csv(existing_b1)
        _validate_rows(built_rows["B1"], "B1", categories, seeds)
    if "B2" in flows:
        b2_rows, b2_meta = _build_b2(config, output_base / "B2", categories, seeds)
        _validate_rows(b2_rows, "B2", categories, seeds)
        outputs["B2"] = _write_flow(config_path, config, "B2", output_base / "B2", b2_rows, b2_meta)
        built_rows["B2"] = b2_rows
    if "C" in flows:
        c_rows, c_meta = _build_c(config, output_base / "C", built_rows["B1"], categories, seeds)
        _validate_rows(c_rows, "C", categories, seeds)
        outputs["C"] = _write_flow(config_path, config, "C", output_base / "C", c_rows, c_meta)
        built_rows["C"] = c_rows
    return [outputs[flow] for flow in flows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--flows", nargs="+", choices=["B1", "B2", "C"], default=["B1", "B2", "C"])
    args = parser.parse_args()
    for output in build(args.config, args.flows):
        print(f"Wrote drift stream to {output}")


if __name__ == "__main__":
    main()
