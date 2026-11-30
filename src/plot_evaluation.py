"""Save figures from the clean and robustness seed summaries."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.clip.corruption_config import CORRUPTION_CONFIG


def plot_clean(summary, path):
    test = summary.loc[summary["split"].eq("test")]
    generators = sorted(test["generator"].unique())
    models = list(test["model"].unique())
    positions = np.arange(len(generators))
    width = 0.8 / len(models)
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for index, model in enumerate(models):
        rows = test.loc[test["model"].eq(model)].set_index("generator").reindex(generators)
        centers = positions + (index - (len(models) - 1) / 2) * width
        axis.bar(centers, rows["auroc_mean"], width, label=model)
        # With one seed there is no sample standard deviation to draw.
        has_std = rows["auroc_std"].notna()
        if has_std.any():
            axis.errorbar(
                centers[has_std], rows.loc[has_std, "auroc_mean"],
                yerr=rows.loc[has_std, "auroc_std"], fmt="none", color="black", capsize=3,
            )
    axis.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axis.set(xticks=positions, xticklabels=generators, ylim=(0, 1.05), ylabel="Mean AUROC")
    axis.set_title("Clean performance on unseen generators")
    axis.legend(loc="lower right")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_robustness(summary, path):
    panels = [
        ("AUROC drop · standard training", summary.loc[summary["training"].eq("clean")],
         "auroc_drop_mean"),
        ("AUROC drop · augmented training", summary.loc[summary["training"].eq("aug")],
         "auroc_drop_mean"),
        ("AUROC gain from augmentation", summary, "augmentation_delta_auroc_mean"),
    ]
    panels = [(title, rows.dropna(subset=[metric]), metric) for title, rows, metric in panels]
    panels = [(title, rows, metric) for title, rows, metric in panels if not rows.empty]
    matrices = [
        rows.pivot(index=["model", "generator"], columns="corruption", values=metric)
        .reindex(columns=list(CORRUPTION_CONFIG))
        for _, rows, metric in panels
    ]
    # Share a zero-centered scale so gains and drops are comparable across panels.
    limit = max(0.01, max(np.nanmax(np.abs(matrix.to_numpy())) for matrix in matrices))
    height_ratios = [max(3, len(matrix)) for matrix in matrices]
    figure, axes = plt.subplots(
        len(matrices), 1, figsize=(10, 2 + 0.55 * sum(height_ratios)),
        height_ratios=height_ratios, squeeze=False, layout="constrained",
    )
    for axis, matrix, (title, _, _) in zip(axes[:, 0], matrices, panels):
        matrix_values = matrix.to_numpy()
        heatmap = axis.imshow(matrix_values, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
        axis.set(
            title=title,
            xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
            yticks=range(len(matrix)), yticklabels=[f"{model} / {gen}" for model, gen in matrix.index],
        )
        axis.tick_params(axis="x", labelrotation=30)
        for row, column in zip(*np.where(np.isfinite(matrix_values))):
            value = matrix_values[row, column]
            color = "white" if abs(value) > 0.7 * limit else "black"
            axis.text(column, row, f"{value:+.3f}", ha="center", va="center", color=color, fontsize=8)
    figure.colorbar(heatmap, ax=list(axes[:, 0]), label="AUROC difference")
    figure.savefig(path, dpi=160)
    plt.close(figure)
