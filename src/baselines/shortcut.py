"""Shortcut baseline: classify real vs. fake from file metadata only, never pixels.

Three feature settings:
    raw_all        raw files: format, JPEG quality, dimensions, file size
    raw_no_format  raw files: dimensions and file size only
    processed      our preprocessed files: same features as raw_all

Two classifiers each (logistic regression, depth-3 decision tree), trained on train,
threshold picked on val, evaluated on val and every held-out generator.

Writes:
    results/preds/shortcut-<clf>_<setting>_seed0.csv   shared prediction format
    results/shortcut_baseline.md                       summary tables

Usage:
    python -m src.baselines.shortcut
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO / "data"))
RESULTS = REPO / "results"
SEED = 0

# IJG standard luminance quantization table (quality 50).
IJG_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
])

SETTINGS = {
    "raw_all": ["is_jpeg", "jpeg_quality", "log_width", "log_height", "aspect", "log_bytes", "bits_per_pixel"],
    "raw_no_format": ["log_width", "log_height", "aspect", "log_bytes", "bits_per_pixel"],
    "processed": ["is_jpeg", "jpeg_quality", "log_width", "log_height", "aspect", "log_bytes", "bits_per_pixel"],
}
CLASSIFIERS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
    "tree": lambda: DecisionTreeClassifier(max_depth=3, random_state=SEED),
}


def jpeg_quality(path):
    """Estimate IJG quality (1-100) from the luminance table; 0 for non-JPEG files."""
    with Image.open(path) as im:
        if im.format != "JPEG" or not getattr(im, "quantization", None):
            return 0.0
        table = np.asarray(im.quantization[0], dtype=float)
    scale = 100 * table.sum() / IJG_LUMA.sum()
    quality = (200 - scale) / 2 if scale <= 100 else 5000 / scale
    return float(np.clip(quality, 1, 100))


def file_features(path, fmt, width, height):
    n_bytes = path.stat().st_size
    return {
        "is_jpeg": float(fmt == "JPEG"),
        "jpeg_quality": jpeg_quality(path),
        "log_width": np.log(width),
        "log_height": np.log(height),
        "aspect": width / height,
        "log_bytes": np.log(n_bytes),
        "bits_per_pixel": 8 * n_bytes / (width * height),
    }


def build_features(manifest):
    cache = DATA_ROOT / "shortcut_features.csv"
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for r in tqdm(manifest.itertuples(), total=len(manifest), desc="Reading file metadata"):
        raw = file_features(DATA_ROOT / r.raw_path, r.raw_format, r.raw_width, r.raw_height)
        proc = file_features(DATA_ROOT / r.path, "JPEG", 224, 224)
        rows.append({"image_id": r.image_id,
                     **{f"raw_{k}": v for k, v in raw.items()},
                     **{f"proc_{k}": v for k, v in proc.items()}})
    feats = pd.DataFrame(rows)
    feats.to_csv(cache, index=False)
    return feats


def columns_for(setting):
    prefix = "proc_" if setting == "processed" else "raw_"
    return [prefix + c for c in SETTINGS[setting]]


def fpr_at_tpr(labels, scores, target_tpr=0.95):
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(fpr[np.searchsorted(tpr, target_tpr)])


def pick_threshold(labels, scores):
    candidates = np.unique(scores)
    accs = [accuracy_score(labels, scores >= t) for t in candidates]
    return float(candidates[int(np.argmax(accs))])


def metrics(labels, scores, threshold):
    preds = scores >= threshold
    single_class = len(np.unique(labels)) < 2
    return {
        "auroc": np.nan if single_class else roc_auc_score(labels, scores),
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
        "fpr@95tpr": np.nan if single_class else fpr_at_tpr(labels, scores),
    }


def main():
    manifest = pd.read_csv(DATA_ROOT / "manifest.csv")
    df = manifest.merge(build_features(manifest), on="image_id")
    train, val = df[df.split == "train"], df[df.split == "val"]
    eval_sets = {"val (SD v1.4)": val}
    eval_sets.update({g: d for g, d in df[df.split == "test"].groupby("generator")})

    (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
    results, trees = [], {}
    for setting in SETTINGS:
        cols = columns_for(setting)
        for clf_name, make in CLASSIFIERS.items():
            clf = make().fit(train[cols], train.label)
            threshold = pick_threshold(val.label.values, clf.predict_proba(val[cols])[:, 1])

            scored = df[df.split != "train"].copy()
            scored["score"] = clf.predict_proba(scored[cols])[:, 1]
            scored.assign(corruption="none", seed=SEED)[
                ["image_id", "generator", "corruption", "seed", "score", "label"]
            ].to_csv(RESULTS / "preds" / f"shortcut-{clf_name}_{setting}_seed{SEED}.csv", index=False)

            for name, part in eval_sets.items():
                s = scored.loc[part.index, "score"].values
                results.append({"setting": setting, "classifier": clf_name, "eval": name,
                                **metrics(part.label.values, s, threshold)})
            if clf_name == "tree":
                trees[setting] = export_text(clf, feature_names=cols, decimals=2)

    res = pd.DataFrame(results)
    res.to_csv(RESULTS / "shortcut_baseline_metrics.csv", index=False)
    write_report(res, trees, df)
    print(res.pivot_table(index=["setting", "classifier"], columns="eval", values="auroc").round(3))


def write_report(res, trees, df):
    lines = ["# Shortcut baseline", "",
             "Classifiers that see only file metadata (format, JPEG quality, dimensions, file size), never pixels. "
             "Trained on SD v1.4 train, threshold chosen on val, single deterministic run (seed 0).", "",
             "- **raw_all**: original files, all metadata.",
             "- **raw_no_format**: original files, dimensions and file size only (format and JPEG quality hidden).",
             "- **processed**: our preprocessed files (224x224, JPEG quality 95), all metadata.", ""]
    for metric in ["auroc", "accuracy", "fpr@95tpr"]:
        table = res.pivot_table(index=["setting", "classifier"], columns="eval", values=metric)
        table = table[["val (SD v1.4)"] + [c for c in table.columns if c != "val (SD v1.4)"]]
        lines += [f"## {metric.upper() if metric == 'auroc' else metric.capitalize()}", "",
                  table.round(3).to_markdown(), ""]
    lines += ["## Processed-file metadata by class", "",
              "Only file size varies after preprocessing; any remaining signal comes from it.", "",
              df.assign(cls=df.label.map({0: "real", 1: "fake"}))
                .groupby(["split", "generator", "cls"])["proc_bits_per_pixel"].median()
                .unstack("cls").round(3).to_markdown(), ""]
    for setting, text in trees.items():
        lines += [f"## Decision tree: {setting}", "", "```", text.rstrip(), "```", ""]
    (RESULTS / "shortcut_baseline.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
