"""Evaluate a fitted CLIP probe on clean or temporary corrupted test features."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from src.clip.corruption_config import CLEAN, CORRUPTION_CONFIG, output_slug
from src.clip.train_clip_probe import frame_for_split, load_archive


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-features", type=Path, default=Path("features/clip_vitl14_clean.npz"))
    parser.add_argument("--features", type=Path, help="Test-only feature cache; defaults to clean cache for --corrupt none.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", choices=("clean", "augmented"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--corrupt", choices=(CLEAN, *CORRUPTION_CONFIG), default=CLEAN)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tmp"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def score_test(data: dict[str, np.ndarray], classifier, threshold: float, seed: int, corruption: str):
    features, rows = frame_for_split(data, "test")
    if rows.empty:
        raise ValueError(f"Feature cache has no test rows: {corruption}")
    labels = rows["label"].to_numpy(dtype=np.int64)
    if len(np.unique(labels)) != 2:
        raise ValueError(f"Test features for {corruption} must include both real and fake labels.")
    if features.shape[1] != classifier.n_features_in_:
        raise ValueError(f"Test feature dimension does not match the probe for {corruption}.")
    positive = list(classifier.classes_).index(1)
    scores = classifier.predict_proba(features)[:, positive]
    rows["corruption"] = corruption
    rows["seed"] = seed
    rows["score"] = scores
    rows["prediction"] = (scores >= threshold).astype(np.int64)
    return rows


def metrics_by_generator(rows: pd.DataFrame, model_name: str, seed: int, threshold: float) -> pd.DataFrame:
    records = []
    for generator, group in rows.groupby("generator", sort=True):
        labels = group["label"].to_numpy(dtype=np.int64)
        if len(np.unique(labels)) != 2:
            raise ValueError(f"Generator {generator} does not contain both classes.")
        records.append(
            {
                "model": model_name,
                "seed": seed,
                "generator": generator,
                "corruption": group["corruption"].iloc[0],
                "n": len(group),
                "accuracy": accuracy_score(labels, group["prediction"]),
                "auroc": roc_auc_score(labels, group["score"]),
                "threshold": threshold,
                "temporary": True,
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    args = parse_args()
    if args.seed < 0:
        raise ValueError("--seed must be non-negative.")
    if not args.output_dir.resolve().is_relative_to(Path("results/tmp").resolve()):
        raise ValueError("Temporary robustness outputs must be saved under results/tmp/.")
    if not args.model.is_file():
        raise FileNotFoundError(f"Probe not found: {args.model}")
    model = joblib.load(args.model)
    if int(model["seed"]) != args.seed:
        raise ValueError(f"Probe seed {model['seed']} does not match --seed {args.seed}.")
    if args.model_name == "augmented" and not model.get("temporary", False):
        raise ValueError("Augmented robustness results must use a temporary augmented probe.")
    if args.model_name == "clean" and args.seed != 0:
        raise ValueError("The clean baseline is seed 0 only; do not report it as varying by seed.")

    clean = load_archive(args.clean_features)
    cache_path = args.features or args.clean_features
    test_data = load_archive(cache_path)
    for data in (clean, test_data):
        if (
            data["model"].item() != model["clip_model"]
            or data["pretrained"].item() != model["pretrained"]
        ):
            raise ValueError("Feature cache does not match the fitted probe's CLIP model.")
    clean_rows = score_test(clean, model["classifier"], float(model["threshold"]), args.seed, CLEAN)
    test_rows = score_test(test_data, model["classifier"], float(model["threshold"]), args.seed, args.corrupt)

    clean_metrics = metrics_by_generator(clean_rows, args.model_name, args.seed, float(model["threshold"]))
    test_metrics = metrics_by_generator(test_rows, args.model_name, args.seed, float(model["threshold"]))
    clean_lookup = clean_metrics.set_index("generator")
    test_metrics["clean_accuracy"] = test_metrics["generator"].map(clean_lookup["accuracy"])
    test_metrics["clean_auroc"] = test_metrics["generator"].map(clean_lookup["auroc"])
    test_metrics["accuracy_drop_vs_clean"] = test_metrics["clean_accuracy"] - test_metrics["accuracy"]
    test_metrics["auroc_drop_vs_clean"] = test_metrics["clean_auroc"] - test_metrics["auroc"]

    slug = output_slug(args.corrupt)
    pred_path = args.output_dir / "preds" / (
        f"clip_{args.model_name}_{slug}_seed{args.seed}.csv"
    )
    metrics_path = args.output_dir / "metrics" / (
        f"clip_{args.model_name}_{slug}_seed{args.seed}.csv"
    )
    for path in (pred_path, metrics_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output already exists: {path} (pass --overwrite to replace it)")
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    test_rows[["image_id", "generator", "corruption", "seed", "score", "label"]].to_csv(
        pred_path, index=False
    )
    test_metrics.to_csv(metrics_path, index=False)
    print(f"Saved predictions: {pred_path}")
    print(f"Saved temporary metrics: {metrics_path}")
    print(test_metrics[["generator", "corruption", "accuracy", "auroc", "accuracy_drop_vs_clean", "auroc_drop_vs_clean"]].to_string(index=False))


if __name__ == "__main__":
    main()
