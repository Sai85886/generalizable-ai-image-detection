"""GenImage dataset from the frozen manifest.

Shared by ResNet-18 and ViT-Tiny training. Reads `splits/manifest.csv` and loads
preprocessed JPEGs under DATA_ROOT (default: <repo>/data).

Usage:
    from src.dataset import GenImageDataset, build_transforms
"""

from __future__ import annotations

import io
import os
import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO / "data"))
MANIFEST_PATH = REPO / "splits" / "manifest.csv"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomJPEGCompression:
    """Re-encode as JPEG with a random quality in [low, high]."""

    def __init__(self, quality_range=(30, 95), p=0.5):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        q = random.randint(*self.quality_range)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomGaussianBlurPIL:
    """PIL Gaussian blur with random radius in [0, max_radius]."""

    def __init__(self, max_radius=3.0, p=0.5):
        self.max_radius = max_radius
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        radius = random.uniform(0.0, self.max_radius)
        if radius < 1e-3:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=radius))


def build_transforms(setting: str = "clean", train: bool = True):
    """ImageNet-normalized transforms. `setting` is clean or aug."""
    ops = []
    if train:
        ops.append(transforms.RandomHorizontalFlip())
        if setting == "aug":
            ops.append(RandomJPEGCompression(quality_range=(30, 95), p=0.5))
            ops.append(RandomGaussianBlurPIL(max_radius=3.0, p=0.5))
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transforms.Compose(ops)


class GenImageDataset(Dataset):
    """One row of the manifest → (image tensor, label, meta dict)."""

    def __init__(
        self,
        split: str | None = None,
        generators: list[str] | None = None,
        transform=None,
        data_root: Path | None = None,
        manifest_path: Path | None = None,
        limit: int | None = None,
    ):
        data_root = Path(data_root) if data_root else DATA_ROOT
        manifest_path = Path(manifest_path) if manifest_path else MANIFEST_PATH
        df = pd.read_csv(manifest_path)
        if split is not None:
            df = df[df.split == split]
        if generators is not None:
            df = df[df.generator.isin(generators)]
        df = df.reset_index(drop=True)
        if limit is not None:
            df = df.iloc[:limit].reset_index(drop=True)

        self.df = df
        self.data_root = data_root
        self.transform = transform or build_transforms(train=False)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self.data_root / row.path
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(float(row.label), dtype=torch.float32)
        meta = {
            "image_id": row.image_id,
            "generator": row.generator,
            "label": int(row.label),
        }
        return img, label, meta


def collate_batch(batch):
    images, labels, metas = zip(*batch)
    return (
        torch.stack(images, 0),
        torch.stack(labels, 0),
        {
            "image_id": [m["image_id"] for m in metas],
            "generator": [m["generator"] for m in metas],
            "label": [m["label"] for m in metas],
        },
    )
