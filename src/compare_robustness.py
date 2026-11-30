"""Measure the clean-to-corrupted AUROC drop for matching model runs."""

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.clip.corruption_config import CLEAN, CORRUPTION_CONFIG
from src.evaluate import read_predictions
from src.plot_evaluation import plot_robustness


# Training scripts use different spellings for the augmentation condition.
PREDICTION_NAME = re.compile(
    r"(clip|vit_tiny|resnet18)_(clean|augmented|aug)(?:_(.+))?_seed(\d+)\.csv"
)
OUTPUT_COLUMNS = [
    "model", "training", "seed", "generator", "corruption", "n",
    "clean_auroc", "corrupted_auroc", "auroc_drop", "augmentation_delta_auroc",
]


def collect_scores(directory, manifest):
    splits = pd.read_csv(manifest, usecols=["image_id", "split", "generator"])
    test_ids = {
        generator: set(group["image_id"])
        for generator, group in splits.loc[splits["split"].eq("test")].groupby("generator")
    }
    groups = {}
    for path in sorted(directory.glob("*.csv")):
        match = PREDICTION_NAME.fullmatch(path.name)
        if not match:
            continue
        model, training, _, seed = match.groups()
        training = "aug" if training == "augmented" else training
        rows = read_predictions(path, manifest)
        if not rows["seed"].eq(int(seed)).all():
            raise ValueError(f"{path.name}: seed differs from prediction rows")
        rows = rows.loc[rows["split"].eq("test")]
        for (generator, setting), group in rows.groupby(["generator", "corruption"]):
            if setting != CLEAN and setting not in CORRUPTION_CONFIG:
                raise ValueError(f"{path.name}: unknown corruption {setting}")
            key = (model, training, int(seed), generator, setting)
            # Some model tools repeat clean scores in multiple files.
            scores = group.set_index("image_id")[["label", "score"]].sort_index()
            if set(scores.index) != test_ids[generator]:
                raise ValueError(f"{path.name}: incomplete test coverage for {key}")
            if key in groups and not groups[key].equals(scores):
                raise ValueError(f"Conflicting scores for {key}")
            groups[key] = scores
    return groups


def summarize(groups):
    results = []
    for key, corrupted in groups.items():
        model, training, seed, generator, setting = key
        if setting == CLEAN:
            continue
        clean = groups.get((model, training, seed, generator, CLEAN))
        if clean is None:
            print(f"Waiting for matching clean predictions for {key}")
            continue
        if not clean.index.equals(corrupted.index):
            raise ValueError(f"Clean and corrupted image IDs differ for {key}")

        # Compare the same model, training condition, seed, and images.
        clean_auc = roc_auc_score(clean["label"], clean["score"])
        corrupted_auc = roc_auc_score(corrupted["label"], corrupted["score"])
        results.append({
            "model": model, "training": training, "seed": seed, "generator": generator,
            "corruption": setting, "n": len(clean), "clean_auroc": clean_auc,
            "corrupted_auroc": corrupted_auc, "auroc_drop": clean_auc - corrupted_auc,
        })

    metrics = pd.DataFrame(results, columns=OUTPUT_COLUMNS[:-1])
    keys = ["model", "seed", "generator", "corruption"]
    baseline = metrics.loc[metrics["training"].eq("clean"), keys + ["corrupted_auroc"]]
    metrics = metrics.merge(
        baseline.rename(columns={"corrupted_auroc": "baseline_auroc"}),
        on=keys, how="left", validate="many_to_one",
    )
    metrics["augmentation_delta_auroc"] = (
        metrics["corrupted_auroc"] - metrics["baseline_auroc"]
    ).where(metrics["training"].eq("aug"))
    return metrics[OUTPUT_COLUMNS].sort_values(keys + ["training"])


def summarize_seeds(metrics):
    keys = ["model", "training", "generator", "corruption"]
    columns = ["clean_auroc", "corrupted_auroc", "auroc_drop", "augmentation_delta_auroc"]
    grouped = metrics.groupby(keys, sort=False)
    summary = grouped[columns].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary["seed_count"] = grouped["seed"].nunique()
    summary["seeds_available"] = grouped["seed"].agg(
        lambda seeds: ",".join(str(seed) for seed in sorted(seeds))
    )
    summary["seeds_expected"] = 3
    # Augmentation comparisons can have fewer seeds than the individual runs.
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.csv"))
    parser.add_argument("--predictions", type=Path, default=Path("results/preds"))
    parser.add_argument("--output", type=Path, default=Path("results/robustness_metrics.csv"))
    args = parser.parse_args()
    metrics = summarize(collect_scores(args.predictions, args.manifest))
    if metrics.empty:
        print("Robustness: waiting for matching clean and corrupted test prediction CSVs.")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output, index=False)
    summary = summarize_seeds(metrics)
    summary_path = args.output.with_name("robustness_summary.csv")
    summary.to_csv(summary_path, index=False)
    plot_robustness(summary, args.output.with_name("robustness_auroc.png"))
    print(f"Wrote {len(summary)} robustness seed summaries to {summary_path}")
    print(f"Wrote {len(metrics)} robustness comparisons to {args.output}")


if __name__ == "__main__":
    main()
