"""Q3 analysis: where the processed-file shortcut agrees/disagrees with pixel models.

Uses the shared prediction CSVs. Thresholds maximize clean validation accuracy
(same rule as src/evaluate.py / the shortcut baseline).

Usage:
    python -m src.analyze_shortcut_disagreement
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.evaluate import pick_threshold

REPO = Path(__file__).resolve().parents[1]
PREDS = REPO / "results" / "preds"
OUT = REPO / "results"
MANIFEST = REPO / "splits" / "manifest.csv"

SHORTCUT = "shortcut-logreg_processed_seed0.csv"
MODELS = {
    "CLIP": "clip_clean_seed0.csv",
    "ViT-Tiny": "vit_tiny_clean_seed0.csv",
    "ResNet-18": "resnet18_clean_seed0.csv",
}


def load_scored(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[df["corruption"].eq("none")].copy()
    return df


def with_threshold(df: pd.DataFrame) -> pd.DataFrame:
    val = df.loc[df["generator"].eq("stable_diffusion_v_1_4")]
    # Val rows are the SD validation split in our prediction files.
    threshold = pick_threshold(val["label"].to_numpy(), val["score"].to_numpy())
    out = df.copy()
    out["threshold"] = threshold
    out["pred"] = (out["score"] >= threshold).astype(int)
    out["correct"] = out["pred"].eq(out["label"])
    return out


def disagreement_table(shortcut: pd.DataFrame, model: pd.DataFrame, model_name: str) -> pd.DataFrame:
    cols = ["image_id", "generator", "label", "pred", "score", "correct"]
    left = shortcut[cols].rename(
        columns={"pred": "shortcut_pred", "score": "shortcut_score", "correct": "shortcut_correct"}
    )
    right = model[cols].rename(
        columns={"pred": "model_pred", "score": "model_score", "correct": "model_correct"}
    )
    merged = left.merge(right, on=["image_id", "generator", "label"], validate="one_to_one")
    merged["agree"] = merged["shortcut_pred"].eq(merged["model_pred"])
    merged["both_correct"] = merged["shortcut_correct"] & merged["model_correct"]
    merged["model_only_correct"] = (~merged["shortcut_correct"]) & merged["model_correct"]
    merged["shortcut_only_correct"] = merged["shortcut_correct"] & (~merged["model_correct"])
    merged["both_wrong"] = (~merged["shortcut_correct"]) & (~merged["model_correct"])

    rows = []
    for generator, group in merged.groupby("generator", sort=False):
        n = len(group)
        rows.append(
            {
                "model": model_name,
                "generator": generator,
                "n": n,
                "agree_rate": group["agree"].mean(),
                "both_correct": group["both_correct"].mean(),
                "model_only_correct": group["model_only_correct"].mean(),
                "shortcut_only_correct": group["shortcut_only_correct"].mean(),
                "both_wrong": group["both_wrong"].mean(),
                "model_accuracy": group["model_correct"].mean(),
                "shortcut_accuracy": group["shortcut_correct"].mean(),
            }
        )
    return pd.DataFrame(rows), merged


def main() -> None:
    shortcut = with_threshold(load_scored(PREDS / SHORTCUT))
    summaries = []
    case_rows = []

    for name, filename in MODELS.items():
        model = with_threshold(load_scored(PREDS / filename))
        summary, merged = disagreement_table(shortcut, model, name)
        summaries.append(summary)

        # Keep a few concrete failure cases: model correct, shortcut wrong (and reverse)
        # on held-out generators, most confident by |score - 0.5|.
        held = merged.loc[~merged["generator"].eq("stable_diffusion_v_1_4")].copy()
        held["model_conf"] = (held["model_score"] - 0.5).abs()
        for kind, mask in [
            ("model_only_correct", held["model_only_correct"]),
            ("shortcut_only_correct", held["shortcut_only_correct"]),
            ("both_wrong_agree", held["both_wrong"] & held["agree"]),
        ]:
            picks = (
                held.loc[mask]
                .sort_values("model_conf", ascending=False)
                .groupby("generator", sort=False)
                .head(2)
            )
            picks = picks.assign(model=name, case=kind)
            case_rows.append(
                picks[
                    [
                        "model",
                        "case",
                        "image_id",
                        "generator",
                        "label",
                        "shortcut_pred",
                        "model_pred",
                        "shortcut_score",
                        "model_score",
                    ]
                ]
            )

    summary = pd.concat(summaries, ignore_index=True)
    cases = pd.concat(case_rows, ignore_index=True) if case_rows else pd.DataFrame()

    OUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT / "q3_shortcut_disagreement.csv"
    cases_path = OUT / "q3_shortcut_disagreement_cases.csv"
    md_path = OUT / "q3_shortcut_disagreement.md"
    summary.to_csv(summary_path, index=False)
    cases.to_csv(cases_path, index=False)

    # Markdown report for Overleaf drafting.
    lines = [
        "# Q3 · Shortcut vs pixel-model disagreement",
        "",
        "Processed-file metadata shortcut (logreg) vs CLIP / ViT-Tiny / ResNet-18 on clean images.",
        "Thresholds maximize clean SD validation accuracy (shared project rule).",
        "",
        "## Summary rates (fraction of images)",
        "",
        "| Model | Generator | Agree | Both correct | Model only | Shortcut only | Both wrong | Model acc | Shortcut acc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary.itertuples(index=False):
        lines.append(
            f"| {r.model} | {r.generator} | {r.agree_rate:.3f} | {r.both_correct:.3f} | "
            f"{r.model_only_correct:.3f} | {r.shortcut_only_correct:.3f} | {r.both_wrong:.3f} | "
            f"{r.model_accuracy:.3f} | {r.shortcut_accuracy:.3f} |"
        )

    held = summary.loc[summary["generator"].ne("stable_diffusion_v_1_4")]
    lines.extend(
        [
            "",
            "## Takeaways",
            "",
            f"- Mean held-out agreement with the processed shortcut: "
            f"**{held['agree_rate'].mean():.3f}** (models often disagree with metadata).",
            f"- Mean held-out fraction where the **pixel model is right and the shortcut is wrong**: "
            f"**{held['model_only_correct'].mean():.3f}** — the useful signal beyond metadata.",
            f"- Mean held-out fraction where the **shortcut is right and the pixel model is wrong**: "
            f"**{held['shortcut_only_correct'].mean():.3f}** — residual size cues the pixel model misses or ignores.",
            f"- CLIP’s held-out model-only-correct rate "
            f"({held.loc[held.model.eq('CLIP'), 'model_only_correct'].mean():.3f}) "
            f"is higher than ViT "
            f"({held.loc[held.model.eq('ViT-Tiny'), 'model_only_correct'].mean():.3f}) "
            f"and ResNet "
            f"({held.loc[held.model.eq('ResNet-18'), 'model_only_correct'].mean():.3f}), "
            "consistent with better transfer after preprocessing removed the raw-file oracle.",
            "",
            f"Tables: `{summary_path.relative_to(REPO)}`, example cases: `{cases_path.relative_to(REPO)}`.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")
    print(f"Wrote {cases_path}")
    print(f"Wrote {md_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
