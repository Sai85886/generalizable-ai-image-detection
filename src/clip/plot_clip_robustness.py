"""Plot temporary CLIP metrics by corruption and held-out generator."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.clip.corruption_config import CLEAN, CORRUPTION_CONFIG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/tmp/clip_robustness_summary.csv"))
    parser.add_argument("--metric", choices=("accuracy", "auroc"), default="auroc")
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.out or Path(f"results/tmp/clip_robustness_{args.metric}.png")
    if not output.resolve().is_relative_to(Path("results/tmp").resolve()):
        raise ValueError("Temporary robustness plots must be saved under results/tmp/.")
    if not args.summary.is_file():
        raise FileNotFoundError(f"Summary CSV not found: {args.summary}")
    data = pd.read_csv(args.summary)
    if not data["temporary"].astype(bool).all():
        raise ValueError("Refusing to plot results not marked as temporary.")

    settings = [CLEAN, *CORRUPTION_CONFIG]
    labels = ["Clean"] + list(CORRUPTION_CONFIG)
    generators = sorted(data["generator"].unique())
    fig, axes = plt.subplots(1, len(generators), figsize=(5 * len(generators), 4.5), sharey=True)
    if len(generators) == 1:
        axes = [axes]
    for axis, generator in zip(axes, generators):
        subset = data.loc[data["generator"] == generator]
        for model, label, color in (
            ("clean", "Clean-trained", "tab:blue"),
            ("augmented", "Augmented-trained", "tab:orange"),
        ):
            model_rows = subset.loc[subset["model"] == model].set_index("corruption")
            means = [model_rows.loc[key, f"{args.metric}_mean"] if key in model_rows.index else np.nan for key in settings]
            deviations = [
                model_rows.loc[key, f"{args.metric}_std"]
                if key in model_rows.index and pd.notna(model_rows.loc[key, f"{args.metric}_std"])
                else 0.0
                for key in settings
            ]
            axis.errorbar(
                np.arange(len(settings)),
                means,
                yerr=deviations,
                marker="o",
                capsize=3,
                label=label,
                color=color,
            )
        axis.set_title(generator)
        axis.set_xticks(np.arange(len(settings)), labels, rotation=45, ha="right")
        axis.set_xlabel("Test condition")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(args.metric.upper())
    axes[-1].legend()
    fig.suptitle(f"CLIP {args.metric.upper()} by test corruption (temporary settings)")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f"Saved temporary plot to {output}")


if __name__ == "__main__":
    main()
