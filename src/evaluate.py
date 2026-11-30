"""Evaluate one model's prediction CSV against the frozen dataset manifest."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve


def read_predictions(predictions_path, manifest_path):
    predictions = pd.read_csv(predictions_path)
    manifest = pd.read_csv(
        manifest_path, usecols=["image_id", "split", "generator", "label"]
    )
    required = {"image_id", "generator", "corruption", "seed", "score", "label"}
    if missing := required.difference(predictions.columns):
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
    if predictions.empty or predictions[list(required)].isna().any().any():
        raise ValueError("Predictions must contain complete rows")
    if predictions.duplicated(["image_id", "seed", "corruption"]).any():
        raise ValueError("Each image can appear only once per seed and corruption")
    if not predictions["score"].between(0, 1).all():
        raise ValueError("Scores must be fake probabilities between 0 and 1")

    # The frozen manifest is the source of truth for splits and labels.
    merged = predictions.merge(
        manifest, on="image_id", how="left", validate="many_to_one",
        suffixes=("", "_manifest"),
    )
    if merged["split"].isna().any():
        raise ValueError("Prediction CSV contains image IDs absent from the manifest")
    for column in ("generator", "label"):
        if not merged[column].eq(merged[f"{column}_manifest"]).all():
            raise ValueError(f"Prediction {column} disagrees with the manifest")
    return merged


def pick_threshold(labels, scores):
    # Maximize clean validation accuracy using the ROC counts. In a tie,
    # choose the lowest observed score, matching the shortcut baseline.
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    positives = np.count_nonzero(labels == 1)
    negatives = len(labels) - positives
    correct = np.rint(tpr * positives) + negatives - np.rint(fpr * negatives)
    observed_thresholds = thresholds[1:]
    observed_correct = correct[1:]
    best = observed_correct == observed_correct.max()
    return float(observed_thresholds[best].min())


def evaluate(predictions, clean_setting="none"):
    rows = []
    for seed, run in predictions.groupby("seed"):
        validation = run.loc[run["split"].eq("val") & run["corruption"].eq(clean_setting)]
        if validation["label"].nunique() != 2:
            raise ValueError(f"Seed {seed} needs clean validation predictions for both classes")
        threshold = pick_threshold(validation["label"].to_numpy(), validation["score"])
        for (split, generator, corruption), group in run.groupby(
            ["split", "generator", "corruption"]
        ):
            if split not in {"val", "test"}:
                continue
            labels = group["label"]
            scores = group["score"]
            predicted = scores >= threshold

            # ROC metrics use the original scores. FPR@95% TPR finds its
            # own operating point and does not use the validation threshold.
            auroc = fpr_at_95_tpr = np.nan
            if labels.nunique() == 2:
                auroc = roc_auc_score(labels, scores)
                fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
                fpr_at_95_tpr = fpr[np.searchsorted(tpr, 0.95)]

            rows.append({
                "seed": seed, "split": split, "generator": generator,
                "corruption": corruption, "n": len(group), "threshold": threshold,
                "auroc": auroc, "accuracy": accuracy_score(labels, predicted),
                "f1": f1_score(labels, predicted, zero_division=0),
                "fpr_at_95_tpr": fpr_at_95_tpr,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.csv"))
    parser.add_argument("--clean-setting", default="none")
    parser.add_argument("--output", type=Path, help="Write a metrics CSV to this path")
    args = parser.parse_args()

    results = evaluate(read_predictions(args.predictions, args.manifest), args.clean_setting)
    if args.output:
        results.to_csv(args.output, index=False)
    else:
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()
