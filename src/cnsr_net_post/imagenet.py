"""Estimate the generic CLIP image-feature prior from ImageNet validation images."""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import WinCLIPEncoder


def _decode_arrow_image(value: dict) -> Image.Image:
    encoded = value.get("bytes")
    if encoded:
        return Image.open(io.BytesIO(encoded)).convert("RGB")
    image_path = value.get("path")
    if image_path:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"ImageNet parquet image path is not present locally: {image_path}")
        return Image.open(path).convert("RGB")
    raise ValueError("ImageNet parquet row has neither encoded image bytes nor a local path")


def _flush_batch(images: list[Image.Image], encoder: WinCLIPEncoder) -> np.ndarray:
    batch = torch.stack([encoder.preprocess(image) for image in images])
    features = encoder.encode_global_images(batch)
    return features.detach().cpu().to(torch.float64).numpy()


def run_imagenet_prior(args) -> None:
    data_dir = Path(args.data_dir).expanduser().resolve()
    files = sorted(data_dir.glob("validation-*.parquet"))
    folder_candidates = [data_dir / "val", data_dir / "validation", data_dir.parent / "val", data_dir.parent / "validation"]
    if data_dir.name.lower() in {"val", "validation"}:
        folder_candidates.insert(0, data_dir)
    image_folder = next((path for path in folder_candidates if path.is_dir()), None)
    image_paths = []
    if not files and image_folder is not None:
        image_paths = sorted(
            path for path in image_folder.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpeg", ".jpg", ".png", ".bmp"}
        )
        if not image_paths:
            image_folder = None
    if not files and image_folder is None:
        raise FileNotFoundError(
            f"No ImageNet validation-*.parquet files found under {data_dir}. "
            "The currently prepared ImageNet path may contain only the test split. "
            "Pass a directory containing `validation-*.parquet` shards or an ImageFolder "
            "named `val`/`validation`. Do not substitute the test split."
        )

    parquet = None
    if files:
        try:
            import pyarrow.parquet as parquet_module
        except ImportError as exc:
            raise RuntimeError("pyarrow is required to read ImageNet validation Parquet files. Run `uv sync`.") from exc
        parquet = parquet_module
    encoder = WinCLIPEncoder(args.backbone, args.weights, args.device)
    feature_sum = np.zeros(encoder.model.visual.output_dim, dtype=np.float64)
    feature_cross_sum = np.zeros((encoder.model.visual.output_dim,) * 2, dtype=np.float64)
    count = 0
    buffered_images: list[Image.Image] = []
    def consume(image: Image.Image) -> bool:
        nonlocal count, feature_sum, feature_cross_sum
        buffered_images.append(image)
        if len(buffered_images) < args.batch_size:
            return False
        features = _flush_batch(buffered_images, encoder)
        feature_sum += features.sum(axis=0)
        feature_cross_sum += features.T @ features
        count += len(features)
        buffered_images.clear()
        return args.max_images is not None and count >= args.max_images

    if files:
        for parquet_path in files:
            file_reader = parquet.ParquetFile(parquet_path)
            stop = False
            for batch in file_reader.iter_batches(batch_size=args.batch_size, columns=["image"]):
                for row in batch.column("image").to_pylist():
                    if args.max_images is not None and count + len(buffered_images) >= args.max_images:
                        stop = True
                        break
                    if consume(_decode_arrow_image(row)):
                        stop = True
                        break
                if stop:
                    break
            if stop:
                break
    else:
        for image_path in image_paths:
            if args.max_images is not None and count + len(buffered_images) >= args.max_images:
                break
            with Image.open(image_path) as image:
                stop = consume(image.convert("RGB"))
            if stop:
                break

    if buffered_images:
        features = _flush_batch(buffered_images, encoder)
        feature_sum += features.sum(axis=0)
        feature_cross_sum += features.T @ features
        count += len(features)
    if count < 2:
        raise ValueError(f"Need at least two ImageNet validation images, found {count}")

    mean = feature_sum / count
    covariance = feature_cross_sum / count - np.outer(mean, mean)
    covariance = (covariance + covariance.T) / 2
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                mean=mean.astype(np.float32),
                covariance=covariance.astype(np.float32),
                count=np.asarray(count, dtype=np.int64),
                backbone=np.asarray(args.backbone),
                weight_sha256=np.asarray(encoder.weight_sha256),
                split=np.asarray("ImageNet validation"),
                source=np.asarray(str(image_folder) if image_folder else str(data_dir)),
                is_smoke=np.asarray(args.max_images is not None),
                image_size=np.asarray(encoder.image_size, dtype=np.int64),
                physical_gpu=np.asarray(-1 if encoder.physical_gpu is None else encoder.physical_gpu, dtype=np.int64),
                cuda_visible_devices=np.asarray(os.environ.get("CUDA_VISIBLE_DEVICES", "")),
            )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved ImageNet prior from {count} validation images: {output}")
