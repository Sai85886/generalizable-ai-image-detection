"""Shared training script for ResNet-18 and ViT-Tiny.

Uses Sudheer's shared loader (`src.data.dataset`), timm models, auto-selects
MPS/CUDA/CPU, mixed precision, checkpoint resume, and Weights & Biases logging.
Writes prediction CSVs in the shared format Gagan's evaluator reads.

Normalization comes from each model's timm pretrained_cfg (ImageNet for ResNet-18,
0.5/0.5 for ViT-Tiny). Augmentation uses RandomBlurJPEG with JPEG quality U[30, 100].

Usage:
    caffeinate -i python -m src.train --model resnet18 --seed 0 --setting clean
    python -m src.train --model resnet18 --seed 0 --eval-only \\
        --checkpoint checkpoints/resnet18_clean_seed0_best.pt
    python -m src.train --model resnet18 --seed 0 --eval-only \\
        --corruption jpeg_75 --checkpoint checkpoints/resnet18_clean_seed0_best.pt

Prediction files:
    results/preds/<model>_<setting>_seed<k>.csv                  # clean eval
    results/preds/<model>_<setting>_<corruption>_seed<k>.csv     # corrupted eval
    columns: image_id, generator, corruption, seed, score, label
"""

from __future__ import annotations

import argparse
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.clip.corruption_config import (
    CLEAN,
    CORRUPTION_CONFIG,
    apply_corruption,
    output_slug,
)
from src.data.dataset import (
    GenImageDataset,
    MANIFEST,
    build_transform,
    load_manifest,
    make_loader,
    norm_stats,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs" / "train.yaml"
CHECKPOINTS = REPO / "checkpoints"
PREDS = REPO / "results" / "preds"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_timm_name(cfg: dict, model_key: str) -> str:
    mapping = cfg.get("models", {})
    if model_key not in mapping:
        known = ", ".join(sorted(mapping)) or "(none)"
        raise ValueError(f"Unknown model key {model_key!r}. Known: {known}")
    return mapping[model_key]


def build_model(timm_name: str, pretrained: bool = True) -> nn.Module:
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=1)


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    name = cfg.get("optimizer", "adamw").lower()
    lr = float(cfg["lr"])
    wd = float(cfg.get("weight_decay", 0.01))
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer: {name}")


def amp_context(device: torch.device, enabled: bool):
    if not enabled or device.type == "cpu":
        from contextlib import nullcontext
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.float16)


def train_one_epoch(model, loader, optimizer, criterion, device, use_amp):
    model.train()
    total_loss, n = 0.0, 0
    for batch in tqdm(loader, desc="train", leave=False):
        images = batch["image"].to(device, non_blocking=device.type == "cuda")
        labels = batch["label"].float().to(device, non_blocking=device.type == "cuda").unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)
        with amp_context(device, use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        bs = images.size(0)
        total_loss += loss.item() * bs
        n += bs
    return total_loss / max(n, 1)


@torch.no_grad()
def predict_loader(model, loader, device, use_amp) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in tqdm(loader, desc="predict", leave=False):
        images = batch["image"].to(device, non_blocking=device.type == "cuda")
        with amp_context(device, use_amp):
            logits = model(images)
        probs = torch.sigmoid(logits.float().squeeze(1)).cpu().numpy()
        labels = batch["label"]
        if torch.is_tensor(labels):
            labels = labels.tolist()
        for i, score in enumerate(probs):
            rows.append({
                "image_id": batch["image_id"][i],
                "generator": batch["generator"][i],
                "score": float(score),
                "label": int(labels[i]),
            })
    return pd.DataFrame(rows)


def val_auroc(model, loader, device, use_amp) -> float:
    df = predict_loader(model, loader, device, use_amp)
    if df["label"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(df["label"], df["score"]))


def save_checkpoint(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, model, optimizer=None, device=None):
    map_location = device or "cpu"
    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def pred_path(model_key: str, setting: str, seed: int, corruption: str = CLEAN) -> Path:
    """Clean evals keep the short name; corrupted evals include the corruption slug."""
    if corruption in (None, CLEAN):
        return PREDS / f"{model_key}_{setting}_seed{seed}.csv"
    return PREDS / f"{model_key}_{setting}_{output_slug(corruption)}_seed{seed}.csv"


def write_predictions(df: pd.DataFrame, model_key: str, setting: str, seed: int,
                      corruption: str = CLEAN):
    PREDS.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["corruption"] = corruption if corruption is not None else CLEAN
    out["seed"] = seed
    out = out[["image_id", "generator", "corruption", "seed", "score", "label"]]
    path = pred_path(model_key, setting, seed, out["corruption"].iloc[0])
    out.to_csv(path, index=False)
    print(f"Wrote {path} ({len(out)} rows)")
    return path


def stratified_sample(df: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    """Balanced real/fake sample so --limit smoke tests are not one-class."""
    if limit <= 0:
        raise ValueError("--limit must be positive")
    if len(df) <= limit:
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)

    n_pos = limit // 2
    n_neg = limit - n_pos
    parts = []
    rng = np.random.RandomState(seed)
    for label, n in ((0, n_neg), (1, n_pos)):
        sub = df[df.label == label]
        if len(sub) < n:
            raise ValueError(
                f"Need {n} images with label={label} for --limit {limit}, found {len(sub)}"
            )
        idx = rng.choice(sub.index.to_numpy(), size=n, replace=False)
        parts.append(df.loc[idx])
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def resolve_corruption_fn(name: str | None):
    """Picklable PIL corruption for make_loader(corruption=...), or None for clean."""
    if name in (None, CLEAN):
        return None
    if name not in CORRUPTION_CONFIG:
        known = ", ".join(CORRUPTION_CONFIG)
        raise ValueError(f"Unknown --corruption {name!r}. Choose from: {CLEAN}, {known}")
    return partial(apply_corruption, name=name)


def _subset_loader(split: str, mean, std, *, train: bool, augment: bool,
                   batch_size: int, num_workers: int, seed: int,
                   limit: int | None, corruption=None, generator: str | None = None):
    """Build a loader, optionally capping with a stratified sample."""
    df = load_manifest(split, generator)
    if limit is not None:
        df = stratified_sample(df, limit, seed)
    ds = GenImageDataset(
        df,
        build_transform(mean, std, train=train, augment=augment),
        corruption=corruption,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train and len(ds) >= batch_size,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed),
    )


def make_loaders(model, cfg, setting: str, seed: int, limit: int | None,
                 corruption: str | None = CLEAN):
    mean, std = norm_stats(model)
    bs = int(cfg["batch_size"])
    nw = int(cfg.get("num_workers", 0))
    augment = setting == "aug"
    corruption_fn = resolve_corruption_fn(corruption)
    common = dict(mean=mean, std=std, batch_size=bs, num_workers=nw, seed=seed)

    # Corruptions apply only at eval time (val/test), never during training.
    if limit is not None:
        train_loader = _subset_loader(
            "train", train=True, augment=augment, limit=limit, corruption=None, **common
        )
        val_loader = _subset_loader(
            "val", train=False, augment=False, limit=limit, corruption=corruption_fn, **common
        )
        test_loader = _subset_loader(
            "test", train=False, augment=False, limit=limit, corruption=corruption_fn, **common
        )
    else:
        train_loader = make_loader("train", train=True, augment=augment, **common)
        val_loader = make_loader("val", train=False, corruption=corruption_fn, **common)
        test_loader = make_loader("test", train=False, corruption=corruption_fn, **common)
    return train_loader, val_loader, test_loader, mean, std


def init_wandb(args, cfg, device):
    if args.no_wandb:
        return None
    try:
        import wandb
    except ImportError:
        print("wandb not installed; continuing without it", file=sys.stderr)
        return None
    return wandb.init(
        project=args.wandb_project,
        name=f"{args.model}_{args.setting}_seed{args.seed}",
        config={
            **cfg,
            "model_key": args.model,
            "setting": args.setting,
            "seed": args.seed,
            "device": str(device),
        },
        reinit=True,
    )


def run_eval(model, val_loader, test_loader, device, use_amp, args, corruption: str = CLEAN):
    val_df = predict_loader(model, val_loader, device, use_amp)
    test_df = predict_loader(model, test_loader, device, use_amp)
    auroc = (
        roc_auc_score(val_df["label"], val_df["score"])
        if val_df["label"].nunique() > 1
        else float("nan")
    )
    print(f"Val AUROC: {auroc:.4f}  (corruption={corruption})")
    for gen, part in test_df.groupby("generator"):
        if part["label"].nunique() < 2:
            continue
        print(f"  {gen} AUROC: {roc_auc_score(part['label'], part['score']):.4f}")
    combined = pd.concat([val_df, test_df], ignore_index=True)
    write_predictions(combined, args.model, args.setting, args.seed, corruption=corruption)
    return auroc


def train(args, cfg):
    set_seed(args.seed)
    device = get_device()
    use_amp = bool(cfg.get("amp", True)) and device.type != "cpu"
    corruption = args.corruption if args.corruption is not None else CLEAN
    print(f"Device: {device}  AMP: {use_amp}  corruption={corruption}")

    timm_name = resolve_timm_name(cfg, args.model)
    model = build_model(timm_name, pretrained=not args.no_pretrained).to(device)
    mean, std = norm_stats(model)
    print(f"Normalization mean={mean} std={std}")

    optimizer = build_optimizer(model, cfg)
    criterion = nn.BCEWithLogitsLoss()

    train_loader, val_loader, test_loader, _, _ = make_loaders(
        model, cfg, args.setting, args.seed, args.limit, corruption=corruption
    )

    ckpt_stem = f"{args.model}_{args.setting}_seed{args.seed}"
    best_path = CHECKPOINTS / f"{ckpt_stem}_best.pt"
    last_path = CHECKPOINTS / f"{ckpt_stem}_last.pt"

    start_epoch = 0
    best_auroc = -1.0
    epochs_no_improve = 0

    resume_path = (
        Path(args.resume)
        if args.resume
        else (last_path if args.resume_auto and last_path.exists() else None)
    )
    if resume_path is not None:
        print(f"Resuming from {resume_path}")
        ckpt = load_checkpoint(resume_path, model, optimizer, device)
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_auroc = float(ckpt.get("best_auroc", -1.0))

    if args.eval_only:
        ckpt_path = Path(args.checkpoint) if args.checkpoint else best_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"No checkpoint at {ckpt_path}")
        load_checkpoint(ckpt_path, model, device=device)
        run_eval(model, val_loader, test_loader, device, use_amp, args, corruption=corruption)
        return

    if corruption != CLEAN:
        raise ValueError("--corruption is only for evaluation; use --eval-only with a checkpoint")

    wb = init_wandb(args, cfg, device)
    epochs = int(cfg["epochs"])
    patience = int(cfg.get("patience", 5))

    for epoch in range(start_epoch, epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, use_amp)
        val_auc = val_auroc(model, val_loader, device, use_amp)
        print(f"  train loss={train_loss:.4f}  val AUROC={val_auc:.4f}")

        if wb is not None:
            import wandb
            wandb.log({"epoch": epoch, "train/loss": train_loss, "val/auroc": val_auc})

        if val_auc > best_auroc:
            best_auroc = val_auc
            epochs_no_improve = 0
            is_best = True
        else:
            epochs_no_improve += 1
            is_best = False

        # Save last after updating best_auroc so resume restores the true best so far.
        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_auroc": best_auroc,
            "model_key": args.model,
            "timm_name": timm_name,
            "setting": args.setting,
            "seed": args.seed,
            "norm_mean": mean,
            "norm_std": std,
            "config": cfg,
        }
        save_checkpoint(last_path, payload)
        if is_best:
            save_checkpoint(best_path, payload)
            print(f"  new best → {best_path}")
        elif epochs_no_improve >= patience:
            print(f"Early stopping after {patience} epochs without val AUROC improvement")
            break

    if best_path.exists():
        load_checkpoint(best_path, model, device=device)
    run_eval(model, val_loader, test_loader, device, use_amp, args, corruption=corruption)

    if wb is not None:
        import wandb
        wandb.summary["best_val_auroc"] = best_auroc
        wandb.finish()


def parse_args():
    corruption_choices = [CLEAN, *CORRUPTION_CONFIG.keys()]
    p = argparse.ArgumentParser(description="Train ResNet-18 / ViT-Tiny on GenImage")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--model", type=str, default=None,
                   help="Model key from config (resnet18, vit_tiny)")
    p.add_argument("--setting", type=str, default=None, choices=["clean", "aug"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None,
                   help="Stratified real/fake cap for smoke tests")
    p.add_argument("--corruption", type=str, default=CLEAN, choices=corruption_choices,
                   help="Eval-time corruption (passed to make_loader); writes a separate preds file")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume")
    p.add_argument("--resume-auto", action="store_true",
                   help="Resume from checkpoints/<run>_last.pt if it exists")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Checkpoint for --eval-only (defaults to best)")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--wandb-project", type=str, default="genimage-detection")
    p.add_argument("--lr", type=float, default=None, help="Override config learning rate")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.model is None:
        args.model = cfg.get("default_model", "resnet18")
    if args.setting is None:
        args.setting = cfg.get("default_setting", "clean")
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.epochs is not None:
        cfg["epochs"] = args.epochs

    if not MANIFEST.exists():
        raise FileNotFoundError(f"Missing manifest at {MANIFEST}")

    train(args, cfg)


if __name__ == "__main__":
    main()
