"""CLIP encoder and WinCLIP global/window feature extraction."""

from __future__ import annotations

import hashlib
import importlib.metadata
import logging
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


DEFAULT_TEMPERATURE = 0.07
DEFAULT_SCALES = (2, 3)


def resolve_physical_gpu(device: str | torch.device, visible_devices: str | None = None) -> int | None:
    """Resolve a selected logical CUDA device and reject physical GPU 1."""
    selected_device = torch.device(device)
    if selected_device.type != "cuda":
        return None
    logical_index = selected_device.index or 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") if visible_devices is None else visible_devices
    if visible is None:
        physical_index = logical_index
    else:
        tokens = [token.strip() for token in visible.split(",") if token.strip()]
        if logical_index >= len(tokens):
            raise RuntimeError(
                f"CUDA device index {logical_index} is outside CUDA_VISIBLE_DEVICES={visible!r}"
            )
        token = tokens[logical_index]
        if not token.isdigit():
            raise RuntimeError(
                "Cannot verify the physical GPU for a non-numeric CUDA_VISIBLE_DEVICES entry. "
                "Use a numeric physical GPU ID to enforce the GPU 1 exclusion."
            )
        physical_index = int(token)
    if physical_index == 1:
        raise RuntimeError(
            "Physical GPU 1 is excluded from this experiment. Select physical GPU 0, 2, or 3."
        )
    return physical_index


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_window_masks(grid_size: tuple[int, int], scale: int) -> Tensor:
    """Return patch indices for sliding windows, shape (scale**2, window_count)."""
    height, width = grid_size
    if scale < 1 or scale > min(height, width):
        raise ValueError(f"Window scale {scale} does not fit grid {grid_size}")
    windows = []
    for top in range(height - scale + 1):
        for left in range(width - scale + 1):
            windows.append(
                [
                    (top + row) * width + left + column
                    for row in range(scale)
                    for column in range(scale)
                ]
            )
    return torch.tensor(windows, dtype=torch.long).transpose(0, 1).contiguous()


def harmonic_aggregate(window_probabilities: Tensor, grid_size: tuple[int, int], masks: Tensor) -> Tensor:
    """Harmonically pool window probabilities over the ViT patch grid."""
    height, width = grid_size
    patch_ids = torch.arange(height * width, device=masks.device).view(-1, 1, 1)
    coverage = masks.unsqueeze(0).eq(patch_ids).any(dim=1)
    inverse_sum = torch.where(
        coverage.unsqueeze(0),
        window_probabilities.clamp_min(torch.finfo(window_probabilities.dtype).tiny).reciprocal().unsqueeze(1),
        0.0,
    ).sum(dim=-1)
    count = coverage.sum(dim=-1).to(window_probabilities.dtype)
    return (count.unsqueeze(0) / inverse_sum).reshape(-1, height, width)


def winclip_patch_map(
    global_logits: Tensor,
    window_logits: dict[int, Tensor],
    grid_size: tuple[int, int],
    masks: dict[int, Tensor],
) -> Tensor:
    """Reproduce WinCLIP's global-plus-scale harmonic patch-map aggregation."""
    scale_maps = [
        harmonic_aggregate(torch.sigmoid(window_logits[scale]), grid_size, masks[scale])
        for scale in sorted(window_logits)
    ]
    global_map = torch.sigmoid(global_logits).reshape(-1, 1, 1).expand(-1, *grid_size)
    all_maps = torch.stack([global_map, *scale_maps], dim=0)
    return all_maps.shape[0] / all_maps.clamp_min(torch.finfo(all_maps.dtype).tiny).reciprocal().sum(dim=0)


class WinCLIPEncoder:
    """Load the local OpenAI ViT-B/16 TorchScript checkpoint and expose WinCLIP features."""

    def __init__(
        self,
        backbone: str,
        weights: str | Path,
        device: str,
        scales: tuple[int, ...] = DEFAULT_SCALES,
    ) -> None:
        try:
            import open_clip
        except ImportError as exc:
            raise RuntimeError("open-clip-torch is required. Run `uv sync` first.") from exc

        self.open_clip = open_clip
        self.backbone = backbone
        self.weights = Path(weights).expanduser().resolve()
        if not self.weights.is_file():
            raise FileNotFoundError(f"CLIP checkpoint not found: {self.weights}")
        requested_device = torch.device(device)
        self.physical_gpu = resolve_physical_gpu(requested_device)
        self.device = (
            torch.device("cuda", requested_device.index or 0)
            if requested_device.type == "cuda"
            else requested_device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device in this process")

        expected_warning = _ExpectedInitializationWarning()
        root_logger = logging.getLogger()
        root_logger.addFilter(expected_warning)
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(backbone, pretrained=None)
        finally:
            root_logger.removeFilter(expected_warning)
        scripted = torch.jit.load(str(self.weights), map_location="cpu")
        state_dict = scripted.state_dict()
        result = self.model.load_state_dict(state_dict, strict=False)
        unexpected = set(result.unexpected_keys) - {"input_resolution", "context_length", "vocab_size"}
        if result.missing_keys or unexpected:
            raise RuntimeError(
                "Local checkpoint does not match the selected OpenCLIP backbone. "
                f"Missing={result.missing_keys}; unexpected={sorted(unexpected)}"
            )
        self.model.visual.output_tokens = True
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(backbone)
        self.scales = tuple(scales)
        self.grid_size = tuple(int(value) for value in self.model.visual.grid_size)
        self.masks = {scale: make_window_masks(self.grid_size, scale).to(self.device) for scale in self.scales}
        self.temperature = DEFAULT_TEMPERATURE
        self.weight_sha256 = sha256_file(self.weights)

    @property
    def image_size(self) -> tuple[int, int]:
        size = self.model.visual.image_size
        if isinstance(size, int):
            return size, size
        return tuple(int(value) for value in size)

    @torch.inference_mode()
    def encode_text(self, prompts: list[str]) -> Tensor:
        tokens = self.tokenizer(prompts).to(self.device)
        return self.model.encode_text(tokens, normalize=False).float()

    @torch.inference_mode()
    def encode_images(self, images: Tensor) -> dict[str, Any]:
        """Encode global and local-window embeddings for one image batch."""
        images = images.to(self.device, non_blocking=self.device.type == "cuda")
        captured: dict[str, Tensor] = {}

        def capture_tokens(_module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor) -> None:
            captured["tokens"] = inputs[0].detach()

        hook = self.model.visual.patch_dropout.register_forward_hook(capture_tokens)
        try:
            global_result = self.model.encode_image(images, normalize=False)
        finally:
            hook.remove()

        if not isinstance(global_result, tuple):
            raise RuntimeError("The selected OpenCLIP visual encoder did not return patch tokens")
        global_features, patch_tokens = global_result
        if self.model.visual.proj is not None:
            patch_features = patch_tokens @ self.model.visual.proj
        else:
            patch_features = patch_tokens
        feature_map = captured.get("tokens")
        if feature_map is None:
            raise RuntimeError("Failed to capture the visual token sequence for local windows")

        batch_size = images.shape[0]
        visual = self.model.visual
        window_features: dict[int, Tensor] = {}
        for scale in self.scales:
            masks = self.masks[scale]
            indices = torch.cat(
                [torch.zeros(1, masks.shape[1], device=self.device, dtype=torch.long), masks + 1],
                dim=0,
            ).transpose(0, 1)
            masked = torch.cat([feature_map.index_select(1, index) for index in indices], dim=0)
            masked = visual.patch_dropout(masked)
            masked = visual.ln_pre(masked)
            masked = visual.transformer(masked)
            pooled, _ = visual._pool(masked)
            if visual.proj is not None:
                pooled = pooled @ visual.proj
            window_features[scale] = pooled.reshape(masks.shape[1], batch_size, -1).permute(1, 0, 2)

        return {
            "global_features": F.normalize(global_features.float(), dim=-1),
            "patch_features": F.normalize(patch_features.float(), dim=-1),
            "window_features": {scale: F.normalize(value.float(), dim=-1) for scale, value in window_features.items()},
        }

    @torch.inference_mode()
    def encode_global_images(self, images: Tensor) -> Tensor:
        """Encode normalized global image features without running WinCLIP windows."""
        images = images.to(self.device, non_blocking=self.device.type == "cuda")
        encoded = self.model.encode_image(images, normalize=False)
        if isinstance(encoded, tuple):
            encoded = encoded[0]
        return F.normalize(encoded.float(), dim=-1)

    def encode_prompt_prototypes(self, class_name: str, normal_prompts: list[str], anomalous_prompts: list[str]) -> dict[str, Any]:
        normal_template_features = self.encode_text(normal_prompts)
        anomalous_template_features = self.encode_text(anomalous_prompts)
        normal_prototype = F.normalize(normal_template_features.mean(dim=0), dim=0)
        anomalous_prototype = F.normalize(anomalous_template_features.mean(dim=0), dim=0)
        return {
            "class_name": class_name,
            "normal_prompts": normal_prompts,
            "anomalous_prompts": anomalous_prompts,
            "normal_template_features": normal_template_features.cpu(),
            "anomalous_template_features": anomalous_template_features.cpu(),
            "normal_template_unit_features": F.normalize(normal_template_features, dim=-1).cpu(),
            "anomalous_template_unit_features": F.normalize(anomalous_template_features, dim=-1).cpu(),
            "normal_prototype": normal_prototype.cpu(),
            "anomalous_prototype": anomalous_prototype.cpu(),
            "delta_text": (anomalous_prototype - normal_prototype).cpu(),
            "temperature": self.temperature,
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone,
            "weight_path": str(self.weights),
            "weight_sha256": self.weight_sha256,
            "image_size": list(self.image_size),
            "grid_size": list(self.grid_size),
            "scales": list(self.scales),
            "temperature": self.temperature,
            "device": str(self.device),
            "physical_gpu": self.physical_gpu,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "open_clip_version": importlib.metadata.version("open-clip-torch"),
            "image_preprocessing": repr(self.preprocess),
            "window_aggregation": "WinCLIP harmonic aggregation over window probabilities; scale maps combined harmonically",
            "image_aggregation": "max(global logit, patch-token logits, all scale-window logits), saved separately from global score",
        }


class _ExpectedInitializationWarning(logging.Filter):
    """Hide OpenCLIP's no-pretrained warning while local checkpoint weights are loaded."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "No pretrained weights loaded for model" not in record.getMessage()
