"""Dataset indexing for MVTec AD, VisA, and Real-IAD."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageRecord:
    dataset: str
    category: str
    class_name: str
    split: str
    label: int
    image_path: str
    mask_path: str = ""

    def as_dict(self) -> dict[str, str | int]:
        return asdict(self)


def _image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _class_name(category: str) -> str:
    return " ".join(category.replace("_", " ").split())


def _mvtec_records(root: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    categories = sorted(
        directory for directory in root.iterdir()
        if directory.is_dir() and (directory / "train" / "good").is_dir()
    )
    if not categories:
        raise FileNotFoundError(f"No MVTec categories with train/good found under {root}")

    for category_dir in categories:
        category = category_dir.name
        class_name = _class_name(category)
        for image in _image_files(category_dir / "train" / "good"):
            records.append(ImageRecord("mvtec", category, class_name, "train", 0, str(image.resolve())))
        for image in _image_files(category_dir / "test" / "good"):
            records.append(ImageRecord("mvtec", category, class_name, "test", 0, str(image.resolve())))
        for defect_dir in sorted((category_dir / "test").iterdir()):
            if not defect_dir.is_dir() or defect_dir.name == "good":
                continue
            for image in _image_files(defect_dir):
                mask = category_dir / "ground_truth" / defect_dir.name / f"{image.stem}_mask.png"
                records.append(
                    ImageRecord(
                        "mvtec", category, class_name, "test", 1,
                        str(image.resolve()), str(mask.resolve()) if mask.is_file() else "",
                    )
                )
    return records


def _visa_records(root: Path) -> list[ImageRecord]:
    split_file = root / "split_csv" / "1cls.csv"
    if not split_file.is_file():
        raise FileNotFoundError(f"VisA official 1-class split not found: {split_file}")
    records: list[ImageRecord] = []
    with split_file.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"object", "split", "label", "image", "mask"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected VisA CSV columns in {split_file}: {reader.fieldnames}")
        for row in reader:
            category = row["object"].strip()
            split = row["split"].strip().lower()
            label_name = row["label"].strip().lower()
            if split not in {"train", "test"}:
                raise ValueError(f"Unexpected VisA split {split!r} in {split_file}")
            if label_name not in {"normal", "anomaly"}:
                raise ValueError(f"Unexpected VisA label {label_name!r} in {split_file}")
            image = (root / row["image"].strip()).resolve()
            if not image.is_file():
                raise FileNotFoundError(f"VisA image listed in the official split is missing: {image}")
            mask_text = row["mask"].strip()
            mask = (root / mask_text).resolve() if mask_text else None
            records.append(
                ImageRecord(
                    "visa", category, _class_name(category), split,
                    int(label_name == "anomaly"), str(image),
                    str(mask) if mask and mask.is_file() else "",
                )
            )
    if not records:
        raise ValueError(f"VisA split is empty: {split_file}")
    return records


def _realiad_records(root: Path) -> list[ImageRecord]:
    json_root = root / "realiad_jsons"
    records: list[ImageRecord] = []
    for annotation in sorted(json_root.glob("*.json")):
        data = json.loads(annotation.read_text(encoding="utf-8"))
        category = annotation.stem
        for split in ("train", "test"):
            for row in data.get(split, []):
                relative = Path(row["image_path"])
                image = (root / category / relative).resolve()
                if not image.is_file():
                    raise FileNotFoundError(f"Real-IAD image listed in {annotation} is missing: {image}")
                mask_value = row.get("mask_path") or ""
                mask = (root / category / mask_value).resolve() if mask_value else None
                label = int(row.get("anomaly_class") != data.get("meta", {}).get("normal_class", "OK"))
                records.append(
                    ImageRecord(
                        "realiad", category, _class_name(category), split, label,
                        str(image), str(mask) if mask and mask.is_file() else "",
                    )
                )
    if not records:
        raise FileNotFoundError(f"No Real-IAD annotations found under {json_root}")
    return records


def dataset_records(data_root: str | Path, dataset: str) -> list[ImageRecord]:
    root = Path(data_root).expanduser().resolve() / dataset
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    loaders = {"mvtec": _mvtec_records, "visa": _visa_records, "realiad": _realiad_records}
    try:
        records = loaders[dataset](root)
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset {dataset!r}; choose from {', '.join(loaders)}") from exc
    return records


def grouped_records(records: Iterable[ImageRecord]) -> dict[tuple[str, str], list[ImageRecord]]:
    groups: dict[tuple[str, str], list[ImageRecord]] = {}
    for record in records:
        groups.setdefault((record.category, record.split), []).append(record)
    return groups


def validate_datasets(data_root: str | Path, datasets: list[str]) -> None:
    for dataset in datasets:
        records = dataset_records(data_root, dataset)
        categories = sorted({row.category for row in records})
        print(f"{dataset}: {len(categories)} categories, {len(records)} images")
        for category in categories:
            rows = [row for row in records if row.category == category]
            train_normal = sum(row.split == "train" and row.label == 0 for row in rows)
            test_normal = sum(row.split == "test" and row.label == 0 for row in rows)
            test_anomaly = sum(row.split == "test" and row.label == 1 for row in rows)
            print(
                f"  {category}: train normal={train_normal}, "
                f"test normal={test_normal}, test anomaly={test_anomaly}"
            )
