"""Compare models on the same clean seed-0 validation and test images."""

import argparse
from pathlib import Path

import pandas as pd

from evaluate import evaluate, read_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("predictions", nargs="+", metavar="MODEL=CSV")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, usecols=["image_id", "split"])
    expected_ids = set(manifest.loc[manifest["split"].isin(["val", "test"]), "image_id"])
    model_results = {}
    for specification in args.predictions:
        model, separator, path = specification.partition("=")
        if not separator or not model or not path or model in model_results:
            parser.error(f"Expected a unique MODEL=CSV argument, got {specification!r}")
        predictions = read_predictions(path, args.manifest)
        clean = predictions.loc[predictions["seed"].eq(0) & predictions["corruption"].eq("none")]

        # A direct comparison requires every model to score the same images.
        actual_ids = set(clean["image_id"])
        if actual_ids != expected_ids:
            parser.error(
                f"{model} clean seed 0 has {len(expected_ids - actual_ids)} missing "
                f"and {len(actual_ids - expected_ids)} extra image IDs"
            )
        model_results[model] = evaluate(clean).assign(model=model)

    metrics = pd.concat(model_results.values(), ignore_index=True)
    columns = ["model", *metrics.columns.drop("model")]
    auroc = metrics.pivot(index=["split", "generator"], columns="model", values="auroc")
    auroc = auroc.reindex(columns=list(model_results))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics[columns].to_csv(args.output_dir / "clean_metrics.csv", index=False)
    auroc.to_csv(args.output_dir / "clean_auroc.csv")
    print("Clean seed-0 AUROC")
    print(auroc.to_string(float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
