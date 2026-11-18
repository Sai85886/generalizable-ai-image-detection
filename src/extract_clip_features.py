"""Extract normalized frozen CLIP image features for a manifest.

Usage:
    python -m src.extract_clip_features
    python -m src.extract_clip_features --manifest /path/to/corrupted_manifest.csv \
        --corruption jpeg_q75 --out features/clip_vitl14_jpeg_q75.npz
"""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from PIL import ImageFilter
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.clip_utils import (
    DEFAULT_MODEL,
    DEFAULT_PRETRAINED,
    default_data_root,
    default_manifest,
    load_clip_model,
    resolve_device,
)


REQUIRED_COLUMNS = {"image_id", "path", "label", "generator", "split"}
CORRUPTIONS = (
    "jpeg_q95",
    "jpeg_q75",
    "jpeg_q50",
    "jpeg_q30",
    "blur_sigma1",
    "blur_sigma2",
    "blur_sigma3",
    "resize_0p5",
    "resize_0p25",
)


class ManifestImages(Dataset):
    def __init__(self, manifest: pd.DataFrame, root: Path, preprocess, corruption: str | None):
        self.paths = [root / path for path in manifest["path"].astype(str)]
        self.preprocess = preprocess
        self.corruption = corruption

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                if self.corruption is not None:
                    image = apply_corruption(image, self.corruption)
                return self.preprocess(image)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Could not load image {path}: {error}") from error


def apply_corruption(image: Image.Image, corruption: str) -> Image.Image:
    if corruption.startswith("jpeg_q"):
        quality = int(corruption.removeprefix("jpeg_q"))
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                return compressed.convert("RGB")
    if corruption.startswith("blur_sigma"):
        sigma = int(corruption.removeprefix("blur_sigma"))
        return image.filter(ImageFilter.GaussianBlur(radius=sigma))
    if corruption.startswith("resize_"):
        scale = {"resize_0p5": 0.5, "resize_0p25": 0.25}[corruption]
        width, height = image.size
        smaller = (max(1, round(width * scale)), max(1, round(height * scale)))
        return image.resize(smaller, Image.Resampling.BICUBIC).resize(
            (width, height),
            Image.Resampling.BICUBIC,
        )
    raise ValueError(f"Unsupported corruption: {corruption}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=default_manifest())
    parser.add_argument("--root", type=Path, default=default_data_root())
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    parser.add_argument("--out", type=Path, default=Path("features/clip_vitl14_clean.npz"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument(
        "--corruption",
        help="Set a constant corruption label; otherwise use the manifest's column or 'none'.",
    )
    parser.add_argument(
        "--apply-corruption",
        choices=CORRUPTIONS,
        help="Apply a JPEG, blur, or downsize-and-upsize transform while loading images.",
    )
    parser.add_argument("--split", choices=("train", "val", "test"), help="Extract only one manifest split.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_manifest(path: Path, corruption: str | None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    manifest = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")
    if manifest.empty:
        raise ValueError(f"Manifest has no image rows: {path}")

    manifest = manifest.copy()
    if corruption is not None:
        manifest["corruption"] = corruption
    elif "corruption" not in manifest:
        manifest["corruption"] = "none"
    if manifest[["image_id", "path", "generator", "split", "corruption"]].isna().any().any():
        raise ValueError("Manifest image identifiers, paths, generators, splits, and corruptions cannot be empty.")
    if manifest.duplicated(["image_id", "corruption"]).any():
        raise ValueError("Manifest contains duplicate image_id/corruption pairs.")

    labels = pd.to_numeric(manifest["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("Manifest labels must be 0 (real) or 1 (fake).")
    manifest["label"] = labels.astype(np.int64)
    return manifest


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")
    if args.out.exists() and not args.overwrite:
        raise FileExistsError(f"Feature cache already exists: {args.out} (pass --overwrite to replace it)")

    if args.apply_corruption and args.corruption not in (None, args.apply_corruption):
        raise ValueError("--corruption and --apply-corruption must have the same value.")
    corruption = args.apply_corruption or args.corruption
    manifest = load_manifest(args.manifest, corruption)
    if args.split:
        manifest = manifest.loc[manifest["split"] == args.split].reset_index(drop=True)
    if manifest.empty:
        raise ValueError("No manifest rows remain after applying the split filter.")
    device = resolve_device(args.device)
    model, preprocess = load_clip_model(args.model, args.pretrained, device)
    images = ManifestImages(manifest, args.root, preprocess, args.apply_corruption)
    loader = DataLoader(
        images,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    batches = []
    with torch.inference_mode():
        for pixels in tqdm(loader, total=len(loader), desc="Extracting CLIP features"):
            pixels = pixels.to(device, non_blocking=device.type == "cuda")
            features = model.encode_image(pixels).float()
            features = torch.nn.functional.normalize(features, p=2, dim=-1)
            batches.append(features.cpu().numpy())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=np.concatenate(batches).astype(np.float32, copy=False),
        image_id=manifest["image_id"].astype(str).to_numpy(dtype=str),
        label=manifest["label"].to_numpy(dtype=np.int64),
        generator=manifest["generator"].astype(str).to_numpy(dtype=str),
        split=manifest["split"].astype(str).to_numpy(dtype=str),
        corruption=manifest["corruption"].astype(str).to_numpy(dtype=str),
        path=manifest["path"].astype(str).to_numpy(dtype=str),
        model=np.asarray(args.model),
        pretrained=np.asarray(args.pretrained),
        normalized=np.asarray(True),
    )
    print(f"Saved {len(manifest):,} normalized feature vectors to {args.out} ({device}).")


if __name__ == "__main__":
    main()
