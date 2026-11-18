"""Shared setup for extracting frozen OpenCLIP image features."""

import os
from pathlib import Path
from typing import Callable

import open_clip
import torch
from PIL import Image
from torch import Tensor
from torch.nn import Module


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "ViT-L-14-quickgelu"
DEFAULT_PRETRAINED = "openai"


def default_data_root() -> Path:
    configured_root = os.environ.get("DATA_ROOT")
    if configured_root:
        return Path(configured_root)

    candidates = (REPO_ROOT / "data", REPO_ROOT / "data" / "genimage_processed")
    for candidate in candidates:
        if (candidate / "processed").is_dir():
            return candidate
    return candidates[0]


def default_manifest() -> Path:
    frozen_manifest = REPO_ROOT / "splits" / "manifest.csv"
    if frozen_manifest.is_file():
        return frozen_manifest
    return default_data_root() / "manifest.csv"


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"

    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available.")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device: {name}")
    return device


def load_clip_model(
    model_name: str,
    pretrained: str,
    device: torch.device,
) -> tuple[Module, Callable[[Image.Image], Tensor]]:
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=device,
    )
    return model.eval(), preprocess


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
