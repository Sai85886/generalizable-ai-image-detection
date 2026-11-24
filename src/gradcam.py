"""Grad-CAM visualizations for ResNet-18.

Loads a trained checkpoint and saves heatmaps for correct and incorrect
predictions on validation / held-out generators.

Usage:
    python -m src.gradcam --checkpoint checkpoints/resnet18_clean_seed0_best.pt
    python -m src.gradcam --checkpoint ... --split test --generator ADM --per-class 4
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    DATA_ROOT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    GenImageDataset,
    build_transforms,
    collate_batch,
)
from src.train import get_device, load_checkpoint, load_config, resolve_timm_name

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs" / "train.yaml"
OUT_DIR = REPO / "results" / "gradcam"


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """CHW ImageNet-normalized tensor → HWC float RGB in [0, 1]."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    img = img * std + mean
    return np.clip(img, 0, 1).astype(np.float32)


def find_target_layer(model: nn.Module):
    """Last conv block for ResNet-style timm models."""
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    # Fallback: last Conv2d in the network
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM")
    return last


@torch.no_grad()
def score_dataset(model, loader, device):
    model.eval()
    rows = []
    for images, labels, meta in tqdm(loader, desc="score"):
        images = images.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits.float().squeeze(1)).cpu().numpy()
        for i, score in enumerate(probs):
            pred = int(score >= 0.5)
            rows.append({
                "image_id": meta["image_id"][i],
                "generator": meta["generator"][i],
                "label": int(meta["label"][i]),
                "score": float(score),
                "pred": pred,
                "correct": pred == int(meta["label"][i]),
            })
    return pd.DataFrame(rows)


def pick_examples(scored: pd.DataFrame, per_class: int):
    """Select correct and incorrect examples, balanced across generators if present."""
    picks = []
    for correct in (True, False):
        subset = scored[scored.correct == correct]
        if subset.empty:
            continue
        for _, part in subset.groupby("generator"):
            ordered = part.assign(conf=(part.score - 0.5).abs()).sort_values(
                "conf", ascending=False
            )
            picks.append(ordered.head(per_class))
    if not picks:
        return scored.head(0)
    return pd.concat(picks, ignore_index=True)


def run_gradcam(model, image_ids, data_root, out_dir, device):
    model.eval()
    target_layer = find_target_layer(model)
    transform = build_transforms(setting="clean", train=False)
    manifest = pd.read_csv(REPO / "splits" / "manifest.csv").set_index("image_id")

    out_dir.mkdir(parents=True, exist_ok=True)
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        for image_id in tqdm(image_ids, desc="gradcam"):
            row = manifest.loc[image_id]
            path = Path(data_root) / row.path
            pil = Image.open(path).convert("RGB")
            tensor = transform(pil).unsqueeze(0).to(device)
            rgb = denormalize(tensor[0])

            # Binary head: target class index 0 (the single logit)
            grayscale = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(0)])
            overlay = show_cam_on_image(rgb, grayscale[0], use_rgb=True)

            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(rgb)
            axes[0].set_title(f"{image_id}\nlabel={int(row.label)}")
            axes[0].axis("off")
            axes[1].imshow(overlay)
            axes[1].set_title("Grad-CAM")
            axes[1].axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"{image_id}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Grad-CAM for ResNet detectors")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--model", type=str, default="resnet18")
    p.add_argument("--split", type=str, default="test", choices=["val", "test"])
    p.add_argument("--generator", type=str, default=None,
                   help="Optional filter, e.g. ADM / BigGAN / Midjourney")
    p.add_argument("--per-class", type=int, default=2,
                   help="Examples per (generator, correct/incorrect) bucket")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = get_device()
    timm_name = resolve_timm_name(cfg, args.model)
    model = timm.create_model(timm_name, pretrained=False, num_classes=1).to(device)
    load_checkpoint(Path(args.checkpoint), model, device=device)

    generators = [args.generator] if args.generator else None
    ds = GenImageDataset(
        split=args.split,
        generators=generators,
        transform=build_transforms(train=False),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_batch, num_workers=0)
    scored = score_dataset(model, loader, device)
    picks = pick_examples(scored, args.per_class)
    print(f"Selected {len(picks)} images "
          f"({picks.correct.sum()} correct, {(~picks.correct).sum()} incorrect)")

    tag = args.generator or args.split
    out_dir = args.out or (OUT_DIR / f"{args.model}_{tag}")
    data_root = Path(os.environ.get("DATA_ROOT", DATA_ROOT))
    run_gradcam(model, picks["image_id"].tolist(), data_root, out_dir, device)

    picks.to_csv(out_dir / "selected.csv", index=False)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
