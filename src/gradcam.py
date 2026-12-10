"""Grad-CAM visualizations for ResNet-18.

Loads a trained checkpoint, selects the validation-accuracy threshold on the
Stable Diffusion v1.4 val split (matching paper metrics), and saves Grad-CAM
heatmaps for the four outcome cells (real kept, real flagged, fake caught,
fake missed) per generator. Uses Sudheer's shared loader with normalization
from the model's timm pretrained_cfg.

Usage:
    python -m src.gradcam --checkpoint checkpoints/resnet18_clean_seed0_best.pt
    python -m src.gradcam --checkpoint ... --split test --generator ADM --per-class 4
"""

from __future__ import annotations

import argparse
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
from tqdm import tqdm

from src.data.dataset import DATA_ROOT, MANIFEST, build_transform, make_loader, norm_stats
from src.evaluate import pick_threshold
from src.train import get_device, load_checkpoint, load_config, resolve_timm_name

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs" / "train.yaml"
OUT_DIR = REPO / "results" / "gradcam"


def denormalize(tensor: torch.Tensor, mean, std) -> np.ndarray:
    """CHW normalized tensor → HWC float RGB in [0, 1]."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.asarray(std) + np.asarray(mean)
    return np.clip(img, 0, 1).astype(np.float32)


def find_target_layer(model: nn.Module):
    """Last conv block for ResNet-style timm models."""
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM")
    return last


@torch.no_grad()
def score_dataset(model, loader, device, threshold: float = 0.5):
    model.eval()
    rows = []
    for batch in tqdm(loader, desc="score"):
        images = batch["image"].to(device)
        logits = model(images)
        probs = torch.sigmoid(logits.float().squeeze(1)).cpu().numpy()
        labels = batch["label"]
        if torch.is_tensor(labels):
            labels = labels.tolist()
        for i, score in enumerate(probs):
            label = int(labels[i])
            pred = int(score >= threshold)
            rows.append({
                "image_id": batch["image_id"][i],
                "generator": batch["generator"][i],
                "label": label,
                "score": float(score),
                "pred": pred,
                "correct": pred == label,
                "threshold": float(threshold),
            })
    return pd.DataFrame(rows)


OUTCOMES = {
    (0, 0): "real kept",
    (0, 1): "real flagged",
    (1, 1): "fake caught",
    (1, 0): "fake missed",
}


def pick_examples(scored: pd.DataFrame, per_class: int, threshold: float = 0.5):
    """Select most-confident examples per (generator, outcome) cell."""
    df = scored.assign(
        conf=(scored.score - threshold).abs(),
        outcome=[OUTCOMES[(l, p)] for l, p in zip(scored.label, scored.pred)],
    )
    picks = []
    for _, gen_part in df.groupby("generator", sort=True):
        for outcome in OUTCOMES.values():
            sub = gen_part[gen_part.outcome == outcome].sort_values("conf", ascending=False)
            if not sub.empty:
                picks.append(sub.head(per_class))
    if not picks:
        return df.head(0)
    return pd.concat(picks, ignore_index=True)


def run_gradcam(model, picks: pd.DataFrame, mean, std, out_dir: Path, device) -> list[dict]:
    model.eval()
    target_layer = find_target_layer(model)
    transform = build_transform(mean, std, train=False)
    manifest = pd.read_csv(MANIFEST).set_index("image_id")

    out_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        for r in tqdm(picks.itertuples(), total=len(picks), desc="gradcam"):
            row = manifest.loc[r.image_id]
            path = DATA_ROOT / row.path
            pil = Image.open(path).convert("RGB")
            tensor = transform(pil).unsqueeze(0).to(device)
            rgb = denormalize(tensor[0], mean, std)

            grayscale = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(0)])
            overlay = show_cam_on_image(rgb, grayscale[0], use_rgb=True)
            panels.append({
                "rgb": rgb,
                "gradcam": overlay,
                "generator": r.generator,
                "outcome": r.outcome,
                "score": float(r.score),
            })

            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(rgb)
            axes[0].set_title(f"{r.image_id}\n{r.outcome} (p={r.score:.2g})", fontsize=9)
            axes[0].axis("off")
            axes[1].imshow(overlay)
            axes[1].set_title("Grad-CAM", fontsize=9)
            axes[1].axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"{r.image_id}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    return panels


def save_grid(panels: list[dict], path: Path):
    """Report figure: rows are outcomes, each generator gets an (image, Grad-CAM) column pair."""
    generators = list(dict.fromkeys(p["generator"] for p in panels))
    outcomes = list(OUTCOMES.values())
    first = {}
    for p in panels:
        first.setdefault((p["generator"], p["outcome"]), p)

    fig, axes = plt.subplots(
        len(outcomes), 2 * len(generators),
        figsize=(2.2 * 2 * len(generators), 2.3 * len(outcomes)),
        squeeze=False,
    )
    for i, outcome in enumerate(outcomes):
        for j, gen in enumerate(generators):
            ax_img, ax_map = axes[i, 2 * j], axes[i, 2 * j + 1]
            p = first.get((gen, outcome))
            if p is not None:
                ax_img.imshow(p["rgb"])
                ax_map.imshow(p["gradcam"])
                ax_map.set_xlabel(f"p(fake)={p['score']:.2g}", fontsize=8)
            for ax in (ax_img, ax_map):
                ax.set_xticks([])
                ax.set_yticks([])
                if p is None:
                    ax.axis("off")
            if i == 0:
                ax_img.set_title(f"{gen}\nimage", fontsize=9)
                ax_map.set_title(f"{gen}\nGrad-CAM", fontsize=9)
        axes[i, 0].set_ylabel(outcome, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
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
                   help="Examples per (generator, outcome) cell")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = get_device()
    timm_name = resolve_timm_name(cfg, args.model)
    model = timm.create_model(timm_name, pretrained=False, num_classes=1).to(device)
    load_checkpoint(Path(args.checkpoint), model, device=device)
    mean, std = norm_stats(model)

    val_loader = make_loader(
        "val",
        mean,
        std,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    val_scored = score_dataset(model, val_loader, device)
    threshold = float(pick_threshold(val_scored["label"].to_numpy(), val_scored["score"]))
    print(f"Validation-accuracy threshold (SD val): {threshold:.6f}")

    loader = make_loader(
        args.split,
        mean,
        std,
        generator=args.generator,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    scored = score_dataset(model, loader, device, threshold=threshold)
    picks = pick_examples(scored, args.per_class, threshold=threshold)
    counts = picks["outcome"].value_counts().reindex(list(OUTCOMES.values()), fill_value=0)
    print("Selected outcome counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()))

    tag = args.generator or args.split
    stem = Path(args.checkpoint).stem.removesuffix("_best")
    out_dir = args.out or (OUT_DIR / f"{stem}_{tag}")
    panels = run_gradcam(model, picks, mean, std, out_dir, device)
    save_grid(panels, out_dir / "grid_gradcam.png")

    picks.to_csv(out_dir / "selected.csv", index=False)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
