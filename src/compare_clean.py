"""Compare models on the same clean validation and test images across seeds."""

import argparse
from pathlib import Path

import pandas as pd

from src.evaluate import evaluate, read_predictions
from src.plot_evaluation import plot_clean


MODELS = {"clip": "CLIP", "vit_tiny": "ViT-Tiny", "resnet18": "ResNet-18"}
EXPECTED_SEEDS = (0, 1, 2)
METRICS = ("auroc", "accuracy", "f1", "fpr_at_95_tpr")


def discover_predictions(directory):
    for model, display_name in MODELS.items():
        for path in sorted(directory.glob(f"{model}_clean_seed*.csv")):
            seed = path.stem.rsplit("_seed", 1)[-1]
            if seed.isdecimal():
                yield display_name, path, int(seed)


def summarize(metrics):
    keys = ["model", "split", "generator"]
    grouped = metrics.groupby(keys, sort=False)
    summary = grouped[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    # Sample standard deviation stays blank until there are at least two runs.
    summary["seed_count"] = grouped["seed"].nunique()
    summary["seeds_available"] = grouped["seed"].agg(
        lambda seeds: ",".join(str(seed) for seed in sorted(seeds))
    )
    summary["seeds_expected"] = len(EXPECTED_SEEDS)
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.csv"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("results/preds"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("predictions", nargs="*", metavar="MODEL=CSV")
    args = parser.parse_args()

    inputs = []
    for specification in args.predictions:
        model, separator, path = specification.partition("=")
        if not separator or not model or not path:
            parser.error(f"Expected MODEL=CSV, got {specification!r}")
        inputs.append((model, Path(path), None))
    if not inputs:
        inputs = list(discover_predictions(args.predictions_dir))
    if not inputs:
        parser.error(f"No clean prediction CSVs found in {args.predictions_dir}")

    manifest = pd.read_csv(args.manifest, usecols=["image_id", "split"])
    expected_ids = set(manifest.loc[manifest["split"].isin(["val", "test"]), "image_id"])
    model_results = {}
    for model, path, filename_seed in inputs:
        predictions = read_predictions(path, args.manifest)
        clean = predictions.loc[predictions["corruption"].eq("none")]
        if clean.empty or (
            filename_seed is not None and not clean["seed"].eq(filename_seed).all()
        ):
            parser.error(f"{path}: missing clean scores or seed does not match filename")

        for seed, run in clean.groupby("seed"):
            key = (model, seed)
            if key in model_results:
                parser.error(f"Duplicate clean run for {model}, seed {seed}")

            # Each seed gets its own validation threshold and must score the frozen split.
            actual_ids = set(run["image_id"])
            if actual_ids != expected_ids:
                parser.error(
                    f"{model} clean seed {seed} has {len(expected_ids - actual_ids)} missing "
                    f"and {len(actual_ids - expected_ids)} extra image IDs"
                )
            model_results[key] = evaluate(run).assign(model=model)

    metrics = pd.concat(model_results.values(), ignore_index=True)
    columns = ["model", *metrics.columns.drop("model")]
    summary = summarize(metrics)
    model_order = list(dict.fromkeys(metrics["model"]))
    auroc = summary.pivot(index=["split", "generator"], columns="model", values="auroc_mean")
    auroc = auroc.reindex(columns=model_order)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics[columns].to_csv(args.output_dir / "clean_metrics.csv", index=False)
    summary.to_csv(args.output_dir / "clean_summary.csv", index=False)
    auroc.to_csv(args.output_dir / "clean_auroc.csv")
    plot_clean(summary, args.output_dir / "clean_auroc.png")
    print("Clean mean AUROC across available seeds")
    print(auroc.to_string(float_format=lambda value: f"{value:.4f}"))
    for model, model_metrics in metrics.groupby("model", sort=False):
        available = set(model_metrics["seed"])
        planned_count = len(available.intersection(EXPECTED_SEEDS))
        seed_list = ", ".join(str(seed) for seed in sorted(available))
        print(f"{model}: {planned_count} of {len(EXPECTED_SEEDS)} planned seeds available ({seed_list})")


if __name__ == "__main__":
    main()
