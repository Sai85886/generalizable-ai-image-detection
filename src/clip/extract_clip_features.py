"""Extract normalized frozen CLIP image features from a manifest."""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.clip.clip_utils import (
    DEFAULT_MODEL,
    DEFAULT_PRETRAINED,
    REPO_ROOT,
    default_data_root,
    default_manifest,
    load_clip_model,
    resolve_device,
)
from src.clip.corruption_config import (
    CLEAN,
    CORRUPTION_CONFIG,
    RANDOM,
    apply_corruption,
    choose_corruption,
    output_slug,
    seed_everything,
)


REQUIRED_COLUMNS = {"image_id", "path", "label", "generator", "split"}


class ManifestImages(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        root: Path,
        preprocess,
        corruption: str,
        seed: int,
        clean_probability: float,
    ):
        self.paths = [root / path for path in manifest["path"].astype(str)]
        self.preprocess = preprocess
        self.corruption = corruption
        self.seed = seed
        self.clean_probability = clean_probability

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor, str]:
        path = self.paths[index]
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
            rng = random.Random(self.seed + index)
            corruption = (
                choose_corruption(rng, self.clean_probability)
                if self.corruption == RANDOM
                else self.corruption
            )
            if corruption != CLEAN:
                image = apply_corruption(image, corruption)
            return index, self.preprocess(image), corruption
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Could not load image {path}: {error}") from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=default_manifest())
    parser.add_argument("--root", type=Path, default=default_data_root())
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument(
        "--corrupt",
        "--apply-corruption",
        dest="corrupt",
        choices=(CLEAN, RANDOM, *CORRUPTION_CONFIG),
        default=CLEAN,
        help="Apply a temporary configured corruption, or seeded random augmentation.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clean-prob", type=float, default=0.5)
    parser.add_argument("--shuffle", action="store_true", help="Shuffle extraction; saved rows remain manifest-aligned.")
    parser.add_argument("--limit", type=int, help="Deterministic stratified slice for smoke tests.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    manifest = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")
    if manifest.empty:
        raise ValueError(f"Manifest has no image rows: {path}")
    if manifest[["image_id", "path", "generator", "split"]].isna().any().any():
        raise ValueError("Manifest image identifiers, paths, generators, and splits cannot be empty.")
    labels = pd.to_numeric(manifest["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("Manifest labels must be 0 (real) or 1 (fake).")
    manifest["label"] = labels.astype(np.int64)
    return manifest


def stratified_limit(manifest: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if limit < 1:
        raise ValueError("--limit must be positive.")
    if limit >= len(manifest):
        return manifest
    groups = list(manifest.groupby(["generator", "label"], sort=True, group_keys=False))
    if limit < len(groups):
        raise ValueError(f"--limit must be at least {len(groups)} to include every generator/label group.")
    quotient, remainder = divmod(limit, len(groups))
    selected = []
    for group_index, (_, group) in enumerate(groups):
        count = quotient + int(group_index < remainder)
        if count > len(group):
            raise ValueError(f"--limit requests too many rows from group {group.name}.")
        selected.append(group.sample(n=count, random_state=seed))
    return pd.concat(selected).sort_index().reset_index(drop=True)


def default_output(split: str | None, corruption: str, seed: int) -> Path:
    if corruption == CLEAN and split is None and seed == 0:
        return Path("features/clip_vitl14_clean.npz")
    return (
        Path("results/tmp/features")
        / f"clip_{split or 'all'}_{output_slug(corruption)}_seed{seed}.npz"
    )


def main() -> None:
    args = parse_args()
    if args.seed < 0:
        raise ValueError("--seed must be non-negative.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")
    if not 0 <= args.clean_prob <= 1:
        raise ValueError("--clean-prob must be between 0 and 1.")
    seed_everything(args.seed)

    manifest = load_manifest(args.manifest)
    if args.split:
        manifest = manifest.loc[manifest["split"] == args.split].reset_index(drop=True)
    if args.limit is not None:
        manifest = stratified_limit(manifest, args.limit, args.seed)
    if manifest.empty:
        raise ValueError("No manifest rows remain after applying the split and limit filters.")

    args.out = args.out or default_output(args.split, args.corrupt, args.seed)
    in_tmp = args.out.resolve().is_relative_to((REPO_ROOT / "results/tmp").resolve())
    temporary_output = args.corrupt != CLEAN or args.limit is not None or in_tmp
    if temporary_output and not args.out.resolve().is_relative_to((REPO_ROOT / "results/tmp").resolve()):
        raise ValueError("Temporary corruption and smoke-test outputs must be saved under results/tmp/.")
    if args.out.exists() and not args.overwrite:
        raise FileExistsError(f"Feature cache already exists: {args.out} (pass --overwrite to replace it)")

    device = resolve_device(args.device)
    model, preprocess = load_clip_model(args.model, args.pretrained, device)
    images = ManifestImages(
        manifest,
        args.root,
        preprocess,
        args.corrupt,
        args.seed,
        args.clean_prob,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        images,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        generator=generator,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    feature_batches = []
    index_batches = []
    corruption_batches = []
    with torch.inference_mode():
        for indices, pixels, corruptions in tqdm(loader, total=len(loader), desc="Extracting CLIP features"):
            pixels = pixels.to(device, non_blocking=device.type == "cuda")
            features = model.encode_image(pixels).float()
            features = torch.nn.functional.normalize(features, p=2, dim=-1)
            feature_batches.append(features.cpu().numpy())
            index_batches.append(indices.numpy())
            corruption_batches.extend(corruptions)

    order = np.argsort(np.concatenate(index_batches))
    features = np.concatenate(feature_batches)[order].astype(np.float32, copy=False)
    applied_corruptions = np.asarray(corruption_batches, dtype=str)[order]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=features,
        image_id=manifest["image_id"].astype(str).to_numpy(dtype=str),
        label=manifest["label"].to_numpy(dtype=np.int64),
        generator=manifest["generator"].astype(str).to_numpy(dtype=str),
        split=manifest["split"].astype(str).to_numpy(dtype=str),
        corruption=applied_corruptions,
        path=manifest["path"].astype(str).to_numpy(dtype=str),
        model=np.asarray(args.model),
        pretrained=np.asarray(args.pretrained),
        normalized=np.asarray(True),
        seed=np.asarray(args.seed, dtype=np.int64),
        temporary=np.asarray(temporary_output),
    )
    print(f"Saved {len(manifest):,} normalized feature vectors to {args.out} ({device}).")


if __name__ == "__main__":
    main()
