"""Aggregate temporary CLIP robustness results across seeds."""

import argparse
from pathlib import Path

import pandas as pd

from src.clip.corruption_config import CLEAN, CORRUPTION_CONFIG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/tmp/metrics"))
    parser.add_argument("--out", type=Path, default=Path("results/tmp/clip_robustness_summary.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.out.resolve().is_relative_to(Path("results/tmp").resolve()):
        raise ValueError("Temporary robustness summaries must be saved under results/tmp/.")
    metric_files = sorted(args.metrics_dir.glob("clip_*.csv"))
    if not metric_files:
        raise FileNotFoundError(f"No per-run metric CSVs found in {args.metrics_dir}.")
    metrics = pd.concat((pd.read_csv(path) for path in metric_files), ignore_index=True)
    if not metrics["temporary"].astype(bool).all():
        raise ValueError("Refusing to aggregate metrics not marked as temporary.")
    if metrics.duplicated(["model", "seed", "generator", "corruption"]).any():
        raise ValueError("Duplicate model/seed/generator/corruption metric rows found.")

    expected_corruptions = {CLEAN, *CORRUPTION_CONFIG}
    for model_name, group in metrics.groupby("model"):
        settings = set(group["corruption"])
        if settings != expected_corruptions:
            missing = sorted(expected_corruptions - settings)
            extra = sorted(settings - expected_corruptions)
            raise ValueError(f"{model_name} settings incomplete; missing={missing}, extra={extra}.")
        for generator, generator_rows in group.groupby("generator"):
            seeds_by_setting = generator_rows.groupby("corruption")["seed"].apply(set)
            expected_seeds = {0} if model_name == "clean" else {0, 1, 2}
            incomplete = {
                setting: sorted(seeds)
                for setting, seeds in seeds_by_setting.items()
                if seeds != expected_seeds
            }
            if incomplete:
                raise ValueError(
                    f"{model_name}/{generator} must have seeds {sorted(expected_seeds)} "
                    f"for every setting; got {incomplete}."
                )

    group_columns = ["model", "generator", "corruption"]
    metric_columns = [
        "accuracy",
        "auroc",
        "accuracy_drop_vs_clean",
        "auroc_drop_vs_clean",
    ]
    grouped = metrics.groupby(group_columns, sort=False)
    summary = grouped[metric_columns].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    summary["n"] = grouped["n"].first().to_numpy()
    summary["seed_count"] = grouped["seed"].nunique().to_numpy()
    summary["temporary"] = True
    order = {name: index for index, name in enumerate((CLEAN, *CORRUPTION_CONFIG))}
    summary["_order"] = summary["corruption"].map(order)
    summary = summary.sort_values(["generator", "_order", "model"]).drop(columns="_order")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)
    print(f"Saved temporary mean/std summary to {args.out}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
