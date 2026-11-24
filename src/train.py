"""Shared training script for ResNet-18 and ViT-Tiny.

Uses timm ImageNet-pretrained models, auto-selects MPS/CUDA/CPU, mixed precision,
checkpoint resume, and Weights & Biases logging. Writes prediction CSVs in the
shared format Gagan's evaluator reads.

Usage:
    caffeinate -i python -m src.train --model resnet18 --seed 0 --setting clean
    python -m src.train --model resnet18 --seed 0 --eval-only \\
        --checkpoint checkpoints/resnet18_clean_seed0_best.pt

Prediction files:
    results/preds/<model>_<setting>_seed<k>.csv
    columns: image_id, generator, corruption, seed, score, label
"""

from __future__ import annotations

import argparse
import os
import random
import sys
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

from src.dataset import GenImageDataset, build_transforms, collate_batch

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
        # nullcontext without importing contextlib at module level for clarity
        from contextlib import nullcontext
        return nullcontext()
    dtype = torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def train_one_epoch(model, loader, optimizer, criterion, device, use_amp):
    model.train()
    total_loss, n = 0.0, 0
    for images, labels, _ in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)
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
    for images, labels, meta in tqdm(loader, desc="predict", leave=False):
        images = images.to(device, non_blocking=True)
        with amp_context(device, use_amp):
            logits = model(images)
        probs = torch.sigmoid(logits.float().squeeze(1)).cpu().numpy()
        for i, score in enumerate(probs):
            rows.append({
                "image_id": meta["image_id"][i],
                "generator": meta["generator"][i],
                "score": float(score),
                "label": int(meta["label"][i]),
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


def write_predictions(df: pd.DataFrame, model_key: str, setting: str, seed: int,
                      corruption: str = "none"):
    PREDS.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["corruption"] = corruption
    out["seed"] = seed
    out = out[["image_id", "generator", "corruption", "seed", "score", "label"]]
    path = PREDS / f"{model_key}_{setting}_seed{seed}.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {path} ({len(out)} rows)")
    return path


def make_loaders(cfg, setting: str, limit: int | None):
    train_tf = build_transforms(setting=setting, train=True)
    eval_tf = build_transforms(setting="clean", train=False)
    bs = int(cfg["batch_size"])
    nw = int(cfg.get("num_workers", 0))

    train_ds = GenImageDataset(split="train", transform=train_tf, limit=limit)
    val_ds = GenImageDataset(split="val", transform=eval_tf, limit=limit)
    test_ds = GenImageDataset(split="test", transform=eval_tf, limit=limit)

    common = dict(batch_size=bs, num_workers=nw, collate_fn=collate_batch,
                  pin_memory=False)
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def init_wandb(args, cfg, device):
    if args.no_wandb:
        return None
    try:
        import wandb
    except ImportError:
        print("wandb not installed; continuing without it", file=sys.stderr)
        return None
    run = wandb.init(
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
    return run


def run_eval(model, val_loader, test_loader, device, use_amp, args):
    val_df = predict_loader(model, val_loader, device, use_amp)
    test_df = predict_loader(model, test_loader, device, use_amp)
    auroc = roc_auc_score(val_df["label"], val_df["score"]) if val_df["label"].nunique() > 1 else float("nan")
    print(f"Val AUROC: {auroc:.4f}")
    for gen, part in test_df.groupby("generator"):
        if part["label"].nunique() < 2:
            continue
        print(f"  {gen} AUROC: {roc_auc_score(part['label'], part['score']):.4f}")
    combined = pd.concat([val_df, test_df], ignore_index=True)
    write_predictions(combined, args.model, args.setting, args.seed)
    return auroc


def train(args, cfg):
    set_seed(args.seed)
    device = get_device()
    use_amp = bool(cfg.get("amp", True)) and device.type != "cpu"
    print(f"Device: {device}  AMP: {use_amp}")

    timm_name = resolve_timm_name(cfg, args.model)
    model = build_model(timm_name, pretrained=not args.no_pretrained).to(device)
    optimizer = build_optimizer(model, cfg)
    criterion = nn.BCEWithLogitsLoss()

    train_loader, val_loader, test_loader = make_loaders(cfg, args.setting, args.limit)

    ckpt_stem = f"{args.model}_{args.setting}_seed{args.seed}"
    best_path = CHECKPOINTS / f"{ckpt_stem}_best.pt"
    last_path = CHECKPOINTS / f"{ckpt_stem}_last.pt"

    start_epoch = 0
    best_auroc = -1.0
    epochs_no_improve = 0

    resume_path = Path(args.resume) if args.resume else (last_path if args.resume_auto and last_path.exists() else None)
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
        run_eval(model, val_loader, test_loader, device, use_amp, args)
        return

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

        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_auroc": best_auroc,
            "model_key": args.model,
            "timm_name": timm_name,
            "setting": args.setting,
            "seed": args.seed,
            "config": cfg,
        }
        save_checkpoint(last_path, payload)

        if val_auc > best_auroc:
            best_auroc = val_auc
            epochs_no_improve = 0
            payload["best_auroc"] = best_auroc
            save_checkpoint(best_path, payload)
            print(f"  new best → {best_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping after {patience} epochs without val AUROC improvement")
                break

    if best_path.exists():
        load_checkpoint(best_path, model, device=device)
    run_eval(model, val_loader, test_loader, device, use_amp, args)

    if wb is not None:
        import wandb
        wandb.summary["best_val_auroc"] = best_auroc
        wandb.finish()


def parse_args():
    p = argparse.ArgumentParser(description="Train ResNet-18 / ViT-Tiny on GenImage")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--model", type=str, default=None,
                   help="Model key from config (resnet18, vit_tiny)")
    p.add_argument("--setting", type=str, default=None, choices=["clean", "aug"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None,
                   help="Optional cap on dataset size (smoke tests)")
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

    # Fail early with a clear message if processed images are missing.
    data_root = Path(os.environ.get("DATA_ROOT", REPO / "data"))
    sample = data_root / "processed"
    if not args.eval_only and not sample.exists() and args.limit is None:
        # Still allow --limit smoke tests against missing data to error in Dataset
        pass
    if not (REPO / "splits" / "manifest.csv").exists():
        raise FileNotFoundError("splits/manifest.csv missing")

    train(args, cfg)


if __name__ == "__main__":
    main()
