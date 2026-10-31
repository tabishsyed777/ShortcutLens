"""Procedural image data for controlled background-correlation experiments."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


CLASS_NAMES = ("circle", "square", "triangle")
BACKGROUND_COLORS = np.asarray(
    [
        [0.82, 0.34, 0.32],
        [0.28, 0.70, 0.43],
        [0.30, 0.45, 0.80],
    ],
    dtype=np.float32,
)
OBJECT_COLORS = np.asarray(
    [
        [0.98, 0.91, 0.61],
        [0.94, 0.97, 0.94],
        [0.96, 0.75, 0.40],
        [0.93, 0.88, 0.99],
    ],
    dtype=np.float32,
)


def _balanced_labels(count: int, rng: np.random.Generator) -> np.ndarray:
    labels = np.arange(count, dtype=np.int64) % len(CLASS_NAMES)
    rng.shuffle(labels)
    return labels


def _background_labels(
    labels: np.ndarray,
    correlation: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Assign matching backgrounds at the requested probability."""
    if not 0.0 <= correlation <= 1.0:
        raise ValueError("correlation must be between 0 and 1")

    backgrounds = labels.copy()
    match = rng.random(len(labels)) < correlation
    alternative = rng.integers(1, len(CLASS_NAMES), size=len(labels))
    backgrounds[~match] = (labels[~match] + alternative[~match]) % len(CLASS_NAMES)
    return backgrounds


def _sample_specs(
    labels: np.ndarray,
    image_size: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    margin = max(13, image_size // 4)
    centers = rng.integers(margin, image_size - margin, size=(len(labels), 2))
    radii = rng.integers(max(6, image_size // 7), max(8, image_size // 5), size=len(labels))
    object_colors = OBJECT_COLORS[rng.integers(0, len(OBJECT_COLORS), size=len(labels))]
    return {
        "labels": labels,
        "centers": centers,
        "radii": radii,
        "object_colors": object_colors,
        "image_size": np.asarray(image_size),
    }


def _render(
    specs: dict[str, np.ndarray],
    background_labels: np.ndarray,
    seed: int,
) -> torch.Tensor:
    labels = specs["labels"]
    centers = specs["centers"]
    radii = specs["radii"]
    colors = specs["object_colors"]
    image_size = int(specs["image_size"])
    rng = np.random.default_rng(seed)

    base = BACKGROUND_COLORS[background_labels][:, :, None, None]
    images = np.broadcast_to(base, (len(labels), 3, image_size, image_size)).copy()
    texture = rng.normal(0.0, 0.025, size=(len(labels), 1, image_size, image_size))
    images = np.clip(images + texture, 0.0, 1.0)

    yy, xx = np.mgrid[0:image_size, 0:image_size]
    for index, label in enumerate(labels):
        center_x, center_y = centers[index]
        radius = radii[index]
        dx = xx - center_x
        dy = yy - center_y

        if label == 0:
            mask = dx * dx + dy * dy <= radius * radius
        elif label == 1:
            mask = (np.abs(dx) <= radius) & (np.abs(dy) <= radius)
        else:
            mask = (
                (dy >= -radius)
                & (dy <= radius)
                & (np.abs(dx) <= (radius - dy) * 0.82)
            )
        images[index, :, mask] = colors[index, :, None]

    return torch.from_numpy(images.astype(np.float32))


def make_environment(
    count: int,
    correlation: float,
    seed: int,
    image_size: int = 56,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate labeled shapes with controllable background-label correlation."""
    if count < 3:
        raise ValueError("count must be at least 3")
    rng = np.random.default_rng(seed)
    labels = _balanced_labels(count, rng)
    backgrounds = _background_labels(labels, correlation, rng)
    specs = _sample_specs(labels, image_size, seed + 10_000)
    images = _render(specs, backgrounds, seed + 20_000)
    return images, torch.from_numpy(labels.copy()).long()


def make_counterfactual_pairs(
    count: int,
    seed: int,
    image_size: int = 56,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render the same objects with matching and changed background colors."""
    rng = np.random.default_rng(seed)
    labels = _balanced_labels(count, rng)
    specs = _sample_specs(labels, image_size, seed + 10_000)
    original = _render(specs, labels, seed + 20_000)
    changed_backgrounds = (labels + 1) % len(CLASS_NAMES)
    counterfactual = _render(specs, changed_backgrounds, seed + 20_000)
    return original, counterfactual, torch.from_numpy(labels.copy()).long()


def to_display_images(images: torch.Tensor, limit: int = 8) -> np.ndarray:
    """Convert NCHW float tensors to NHWC uint8 images for the UI."""
    array: Any = images.detach().cpu().numpy()[:limit]
    array = np.transpose(array, (0, 2, 3, 1))
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)
