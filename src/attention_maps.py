"""Attention maps for ViT-Tiny.

Loads a trained checkpoint, picks the validation-accuracy threshold on SD v1.4 val (as in
the paper metrics and src.gradcam), scores a split, and for the most confident examples of
each outcome per generator (real kept, real flagged as fake, fake caught, fake missed) saves:
    - attention rollout (Abnar & Zuidema, 2020): head-averaged attention with the residual
      connection added, multiplied through all layers, read from the CLS token;
    - last-layer CLS attention, averaged over heads.
Both are class-agnostic: they show where the model looks, not which evidence pushed it
toward "fake".

Usage:
    python -m src.attention_maps --checkpoint checkpoints/vit_tiny_clean_seed0_best.pt
    python -m src.attention_maps --checkpoint ... --split test --generator ADM --per-outcome 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam.utils.image import show_cam_on_image
from tqdm import tqdm

from src.data.dataset import DATA_ROOT, MANIFEST, build_transform, make_loader, norm_stats
from src.evaluate import pick_threshold
from src.gradcam import denormalize, score_dataset
from src.train import get_device, load_checkpoint, load_config, resolve_timm_name

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs" / "train.yaml"
OUT_DIR = REPO / "results" / "attention"


OUTCOMES = {(0, 0): "real kept", (0, 1): "real flagged", (1, 1): "fake caught", (1, 0): "fake missed"}


def pick_outcomes(scored: pd.DataFrame, per_outcome: int, threshold: float = 0.5) -> pd.DataFrame:
    """Most confident `per_outcome` examples of each (generator, label, prediction) cell.
    Empty cells (e.g. no fakes caught on a generator) are skipped."""
    scored = scored.assign(conf=(scored.score - threshold).abs(),
                           outcome=[OUTCOMES[(l, p)] for l, p in zip(scored.label, scored.pred)])
    order = {name: i for i, name in enumerate(OUTCOMES.values())}
    picks = (scored.sort_values("conf", ascending=False)
             .groupby(["generator", "outcome"]).head(per_outcome))
    return (picks.assign(_o=picks.outcome.map(order))
            .sort_values(["generator", "_o", "conf"], ascending=[True, True, False])
            .drop(columns="_o").reset_index(drop=True))


class AttentionRecorder:
    """Collects per-layer attention probabilities (B, heads, tokens, tokens) on each forward."""

    def __init__(self, model):
        self.maps: list[torch.Tensor] = []
        self.handles = []
        for block in model.blocks:
            # The fused SDPA kernel never materializes the attention matrix.
            block.attn.fused_attn = False
            self.handles.append(block.attn.attn_drop.register_forward_hook(self._hook))

    def _hook(self, module, inputs, output):
        self.maps.append(output.detach().float().cpu())

    def clear(self):
        self.maps = []

    def remove(self):
        for h in self.handles:
            h.remove()


def rollout(maps: list[torch.Tensor], num_prefix_tokens: int = 1) -> torch.Tensor:
    """(B, grid*grid) CLS-to-patch attention rollout."""
    result = None
    for attn in maps:
        a = attn.mean(dim=1)
        a = 0.5 * a + 0.5 * torch.eye(a.size(-1))
        a = a / a.sum(dim=-1, keepdim=True)
        result = a if result is None else a @ result
    return result[:, 0, num_prefix_tokens:]


def last_layer_cls(maps: list[torch.Tensor], num_prefix_tokens: int = 1) -> torch.Tensor:
    return maps[-1].mean(dim=1)[:, 0, num_prefix_tokens:]


def to_heatmap(patch_scores: torch.Tensor, size: int) -> np.ndarray:
    """(grid*grid,) scores -> (size, size) map scaled to [0, 1]."""
    grid = int(patch_scores.numel() ** 0.5)
    m = patch_scores.reshape(1, 1, grid, grid)
    m = F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return m.numpy().astype(np.float32)


@torch.no_grad()
def run_attention(model, picks: pd.DataFrame, mean, std, out_dir: Path, device) -> list[dict]:
    model.eval()
    recorder = AttentionRecorder(model)
    transform = build_transform(mean, std, train=False)
    manifest = pd.read_csv(MANIFEST).set_index("image_id")
    out_dir.mkdir(parents=True, exist_ok=True)

    panels = []
    for r in tqdm(picks.itertuples(), total=len(picks), desc="attention"):
        pil = Image.open(DATA_ROOT / manifest.loc[r.image_id].path).convert("RGB")
        tensor = transform(pil).unsqueeze(0).to(device)
        recorder.clear()
        model(tensor)
        rgb = denormalize(tensor[0], mean, std)
        size = rgb.shape[0]
        maps = {
            "rollout": to_heatmap(rollout(recorder.maps, model.num_prefix_tokens)[0], size),
            "last-layer CLS": to_heatmap(last_layer_cls(recorder.maps, model.num_prefix_tokens)[0], size),
        }
        title = f"{r.generator} | {r.outcome} | p(fake)={r.score:.2g}"
        panel = {"rgb": rgb, "title": title, "generator": r.generator, "outcome": r.outcome,
                 "score": r.score,
                 **{k: show_cam_on_image(rgb, v, use_rgb=True) for k, v in maps.items()}}
        panels.append(panel)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, key in zip(axes, ["rgb", "rollout", "last-layer CLS"]):
            ax.imshow(panel[key])
            ax.set_title(r.image_id if key == "rgb" else key, fontsize=9)
            ax.axis("off")
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"{r.image_id}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    recorder.remove()
    return panels


def save_grid(panels: list[dict], path: Path, key: str = "rollout"):
    """Report figure: rows are outcomes, each generator gets an (image, overlay) column pair,
    showing the most confident example per cell. Empty cells stay blank."""
    generators = list(dict.fromkeys(p["generator"] for p in panels))
    outcomes = list(OUTCOMES.values())
    first = {}
    for p in panels:
        first.setdefault((p["generator"], p["outcome"]), p)

    fig, axes = plt.subplots(len(outcomes), 2 * len(generators),
                             figsize=(2.2 * 2 * len(generators), 2.3 * len(outcomes)), squeeze=False)
    for i, outcome in enumerate(outcomes):
        for j, gen in enumerate(generators):
            ax_img, ax_map = axes[i, 2 * j], axes[i, 2 * j + 1]
            p = first.get((gen, outcome))
            if p is not None:
                ax_img.imshow(p["rgb"])
                ax_map.imshow(p[key])
                ax_map.set_xlabel(f"p(fake)={p['score']:.2g}", fontsize=8)
            for ax in (ax_img, ax_map):
                ax.set_xticks([])
                ax.set_yticks([])
                if p is None:
                    ax.axis("off")
            if i == 0:
                ax_img.set_title(f"{gen}\nimage", fontsize=9)
                ax_map.set_title(f"{gen}\n{key}", fontsize=9)
        axes[i, 0].set_ylabel(outcome, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Attention maps for ViT detectors")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--model", type=str, default="vit_tiny")
    p.add_argument("--split", type=str, default="test", choices=["val", "test"])
    p.add_argument("--generator", type=str, default=None,
                   help="Optional filter, e.g. ADM / BigGAN / Midjourney")
    p.add_argument("--per-outcome", type=int, default=2,
                   help="Examples per (generator, outcome) cell")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = get_device()
    model = timm.create_model(resolve_timm_name(cfg, args.model), pretrained=False,
                              num_classes=1).to(device)
    load_checkpoint(Path(args.checkpoint), model, device=device)
    mean, std = norm_stats(model)

    loader = make_loader(args.split, mean, std, generator=args.generator,
                         batch_size=args.batch_size, num_workers=args.num_workers)
    val = score_dataset(model, make_loader("val", mean, std, batch_size=args.batch_size,
                                           num_workers=args.num_workers), device)
    threshold = pick_threshold(val.label.to_numpy(), val.score)
    print(f"Validation-accuracy threshold: {threshold:.4f}")
    scored = val if args.split == "val" else score_dataset(model, loader, device, threshold)
    if args.split == "val":
        scored = scored.assign(pred=(scored.score >= threshold).astype(int))
    picks = pick_outcomes(scored, args.per_outcome, threshold)
    print(scored.assign(outcome=[OUTCOMES[(l, p)] for l, p in zip(scored.label, scored.pred)])
          .groupby(["generator", "outcome"]).size().unstack(fill_value=0).to_string())
    print(f"Selected {len(picks)} images")

    tag = args.generator or args.split
    out_dir = args.out or (OUT_DIR / f"{Path(args.checkpoint).stem.removesuffix('_best')}_{tag}")
    panels = run_attention(model, picks, mean, std, out_dir, device)
    save_grid(panels, out_dir / "grid_rollout.png")
    save_grid(panels, out_dir / "grid_last_layer.png", key="last-layer CLS")
    picks.to_csv(out_dir / "selected.csv", index=False)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
