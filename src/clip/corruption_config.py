"""Plan-aligned corruption settings and the temporary swappable adapter.

The PIL implementation remains temporary until it is replaced by the shared
corruption implementation used by every model.
"""

from __future__ import annotations

import random
from io import BytesIO
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter


TEMPORARY = True
ACTIVE_BACKEND = "temporary_pil"
CLEAN = "none"
RANDOM = "random"

# Section 7 defines these test corruptions. Keep augmentation limited to JPEG
# and blur, as specified by the plan's augmentation ablation.
CORRUPTION_CONFIG: dict[str, dict[str, int | float | str]] = {
    "jpeg_95": {"kind": "jpeg", "quality": 95},
    "jpeg_75": {"kind": "jpeg", "quality": 75},
    "jpeg_50": {"kind": "jpeg", "quality": 50},
    "jpeg_30": {"kind": "jpeg", "quality": 30},
    "blur_1": {"kind": "blur", "sigma": 1.0},
    "blur_2": {"kind": "blur", "sigma": 2.0},
    "blur_3": {"kind": "blur", "sigma": 3.0},
    "resize_0.5": {"kind": "resize", "scale": 0.5},
    "resize_0.25": {"kind": "resize", "scale": 0.25},
}
TRAIN_AUGMENTATION_CORRUPTIONS = tuple(
    name for name, params in CORRUPTION_CONFIG.items() if params["kind"] in {"jpeg", "blur"}
)

CorruptionApplier = Callable[[Image.Image, str], Image.Image]
_BACKENDS: dict[str, CorruptionApplier] = {}


def register_corruption_backend(name: str, applier: CorruptionApplier) -> None:
    """Register a project corruption function without changing consumers."""
    if not name or name == "temporary_pil":
        raise ValueError("Choose a non-empty backend name other than 'temporary_pil'.")
    _BACKENDS[name] = applier


def activate_corruption_backend(name: str) -> None:
    """Switch all consumers to a registered corruption backend."""
    global ACTIVE_BACKEND
    if name != "temporary_pil" and name not in _BACKENDS:
        raise ValueError(f"Corruption backend {name!r} has not been registered.")
    ACTIVE_BACKEND = name


def seed_everything(seed: int) -> None:
    # Only model seeding needs PyTorch. Image preparation uses Pillow.
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _temporary_pil(img: Image.Image, name: str) -> Image.Image:
    try:
        params = CORRUPTION_CONFIG[name]
    except KeyError as error:
        raise ValueError(f"Unknown corruption {name!r}; choose from {tuple(CORRUPTION_CONFIG)}.") from error

    kind = params["kind"]
    if kind == "jpeg":
        with BytesIO() as buffer:
            img.convert("RGB").save(buffer, format="JPEG", quality=int(params["quality"]))
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                return compressed.convert("RGB")
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=float(params["sigma"])))
    if kind == "resize":
        width, height = img.size
        scale = float(params["scale"])
        reduced_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return img.resize(reduced_size, Image.Resampling.BICUBIC).resize(
            (width, height),
            Image.Resampling.BICUBIC,
        )
    raise ValueError(f"Unsupported temporary corruption kind: {kind!r}.")


def apply_corruption(img: Image.Image, name: str) -> Image.Image:
    """Apply a configured transform using the selected backend.

    To integrate Gagan's module, register its adapter and set ACTIVE_BACKEND to
    the registered key. All callers continue using this function.
    """
    if name == CLEAN:
        return img.copy()
    if name not in CORRUPTION_CONFIG:
        raise ValueError(f"Unknown corruption {name!r}; choose from {tuple(CORRUPTION_CONFIG)}.")
    if ACTIVE_BACKEND == "temporary_pil":
        return _temporary_pil(img, name)
    try:
        applier = _BACKENDS[ACTIVE_BACKEND]
    except KeyError as error:
        raise RuntimeError(
            f"Corruption backend {ACTIVE_BACKEND!r} is not registered. "
            "Register Gagan's adapter before running transforms."
        ) from error
    return applier(img, name)


def output_slug(name: str) -> str:
    """Return a path-safe corruption name without changing prediction labels."""
    return name.replace(".", "p")


def choose_corruption(rng: random.Random, clean_probability: float) -> str:
    if not 0 <= clean_probability <= 1:
        raise ValueError("clean_probability must be between 0 and 1.")
    if rng.random() < clean_probability:
        return CLEAN
    return rng.choice(TRAIN_AUGMENTATION_CORRUPTIONS)
