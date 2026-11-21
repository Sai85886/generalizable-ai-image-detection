"""Dataset loader and transforms shared by ResNet-18 and ViT-Tiny.

Reads the frozen manifest (splits/manifest.csv). Image paths in it are relative to DATA_ROOT
(default: data/ at the repo root). Each item is a dict with the image tensor, label
(0 = real, 1 = fake), image_id, and generator, so prediction files can be written straight
from a batch.

Images are already 224x224 JPEG q95, so there is no resizing or random cropping: rescaling
would change the very pixel statistics the detectors are supposed to learn. Training uses
horizontal flips only; augment=True adds random blur + JPEG (Wang et al., 2020) for the
augmentation ablation.

Usage:
    from src.data.dataset import make_loader, norm_stats
    mean, std = norm_stats(model)                      # from the timm pretrained config
    train_loader = make_loader("train", mean, std, train=True, seed=0)
    val_loader = make_loader("val", mean, std)
    adm_loader = make_loader("test", mean, std, generator="ADM")

    python -m src.data.dataset                         # check the data and time a few batches
"""

from __future__ import annotations

import argparse
import os
import random
import time
from io import BytesIO
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO / "data"))
MANIFEST = REPO / "splits" / "manifest.csv"

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TRAIN_GENERATOR = "stable_diffusion_v_1_4"
TEST_GENERATORS = ("ADM", "BigGAN", "Midjourney")


def load_manifest(split: Optional[str] = None, generator: Optional[str] = None) -> pd.DataFrame:
    df = pd.read_csv(MANIFEST)
    if split is not None:
        df = df[df.split == split]
    if generator is not None:
        df = df[df.generator == generator]
    if df.empty:
        raise ValueError(f"No images for split={split!r}, generator={generator!r}")
    return df.reset_index(drop=True)


def eval_sets() -> dict[str, tuple[str, str]]:
    """Every evaluation set as name -> (split, generator): SD v1.4 val plus each held-out generator."""
    return {"val": ("val", TRAIN_GENERATOR), **{g: ("test", g) for g in TEST_GENERATORS}}


def norm_stats(model) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Mean/std the timm model was pretrained with (ImageNet for ResNet-18, 0.5 for ViT-Tiny)."""
    cfg = model.pretrained_cfg
    return tuple(cfg["mean"]), tuple(cfg["std"])


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    with BytesIO() as buf:
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as out:
            return out.convert("RGB")


class RandomBlurJPEG:
    """Wang et al. (2020) augmentation: Gaussian blur with sigma ~ U[0, 3] and JPEG with
    quality ~ U[30, 100], each applied independently with probability p."""

    def __init__(self, p: float = 0.5, sigma: tuple[float, float] = (0.0, 3.0),
                 quality: tuple[int, int] = (30, 100)):
        self.p, self.sigma, self.quality = p, sigma, quality

    def __call__(self, img: Image.Image) -> Image.Image:
        # Python's `random` is reseeded per DataLoader worker by torch, so this is reproducible.
        if random.random() < self.p:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(*self.sigma)))
        if random.random() < self.p:
            img = jpeg(img, random.randint(*self.quality))
        return img

    def __repr__(self) -> str:
        return f"{type(self).__name__}(p={self.p}, sigma={self.sigma}, quality={self.quality})"


def build_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD, train: bool = False,
                    augment: bool = False) -> T.Compose:
    steps = []
    if train:
        if augment:
            steps.append(RandomBlurJPEG())
        steps.append(T.RandomHorizontalFlip())
    steps += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(steps)


def check_files(df: pd.DataFrame, root: Path = DATA_ROOT) -> None:
    missing = [p for p in df.path if not (root / p).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(df)} images missing under {root} (first: {missing[0]}). "
            "Unzip genimage_processed.zip into data/ so that data/processed/... exists, "
            "or set DATA_ROOT.")


class GenImageDataset(Dataset):
    """Images listed in a manifest slice.

    corruption is an optional PIL -> PIL function applied before the transform (for the
    robustness study). It must be picklable (a module-level function or class, not a lambda)
    because macOS DataLoader workers are spawned processes.
    """

    def __init__(self, manifest: pd.DataFrame, transform: Callable,
                 corruption: Optional[Callable[[Image.Image], Image.Image]] = None,
                 root: Path = DATA_ROOT):
        check_files(manifest, root)
        self.paths = [root / p for p in manifest.path]
        self.labels = manifest.label.astype(int).tolist()
        self.image_ids = manifest.image_id.tolist()
        self.generators = manifest.generator.tolist()
        self.transform = transform
        self.corruption = corruption

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        if self.corruption is not None:
            img = self.corruption(img)
        return {"image": self.transform(img), "label": self.labels[i],
                "image_id": self.image_ids[i], "generator": self.generators[i]}


def make_loader(split: str, mean=IMAGENET_MEAN, std=IMAGENET_STD, generator: Optional[str] = None,
                train: bool = False, augment: bool = False,
                corruption: Optional[Callable[[Image.Image], Image.Image]] = None,
                batch_size: int = 64, num_workers: int = 4, seed: int = 0) -> DataLoader:
    """DataLoader for one split (optionally one generator). train=True shuffles with a seeded
    generator, drops the last partial batch, and enables flips (plus blur/JPEG if augment)."""
    if augment and not train:
        raise ValueError("augment=True only applies to training; use corruption= for evaluation")
    ds = GenImageDataset(load_manifest(split, generator), build_transform(mean, std, train, augment),
                         corruption)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=train, drop_last=train, num_workers=num_workers,
        persistent_workers=num_workers > 0, pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed),
    )


def main():
    parser = argparse.ArgumentParser(description="Check the processed data and time the loader.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--batches", type=int, default=20)
    args = parser.parse_args()

    df = load_manifest()
    print(f"Manifest: {MANIFEST}\nData root: {DATA_ROOT}\n")
    print(df.groupby(["split", "generator"]).label.agg(real=lambda s: (s == 0).sum(),
                                                         fake=lambda s: (s == 1).sum()).to_string())
    check_files(df)
    print(f"\nAll {len(df)} images found.")

    bad = []
    for path in df.groupby(["split", "generator", "label"]).head(50).path:
        with Image.open(DATA_ROOT / path) as im:
            if im.size != (IMAGE_SIZE, IMAGE_SIZE) or im.format != "JPEG":
                bad.append((path, im.size, im.format))
    if bad:
        raise ValueError(f"{len(bad)} sampled images are not {IMAGE_SIZE}x{IMAGE_SIZE} JPEG, e.g. {bad[0]}")
    print(f"Sampled images are {IMAGE_SIZE}x{IMAGE_SIZE} JPEG.")

    for augment in (False, True):
        loader = make_loader("train", train=True, augment=augment, batch_size=args.batch_size,
                             num_workers=args.num_workers)
        it = iter(loader)
        batch = next(it)
        start = time.perf_counter()
        for _ in range(args.batches - 1):
            next(it)
        rate = (args.batches - 1) * args.batch_size / (time.perf_counter() - start)
        print(f"\ntrain loader (augment={augment}): image {tuple(batch['image'].shape)} "
              f"{batch['image'].dtype}, label {batch['label'][:8].tolist()}..., "
              f"fake fraction {batch['label'].float().mean():.2f}, {rate:.0f} images/s")


if __name__ == "__main__":
    main()
