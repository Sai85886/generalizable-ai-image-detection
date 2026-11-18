"""Fit or apply a logistic-regression probe to cached CLIP features.

Usage:
    python -m src.train_clip_probe
    python -m src.train_clip_probe --features features/clip_vitl14_jpeg_q75.npz \
        --model checkpoints/clip_linear_probe_seed0.joblib --setting jpeg_q75 --seed 0
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


FEATURE_KEYS = {
    "features",
    "image_id",
    "label",
    "generator",
    "split",
    "corruption",
    "model",
    "pretrained",
    "normalized",
}
ROW_KEYS = {"image_id", "label", "generator", "split", "corruption"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("features/clip_vitl14_clean.npz"))
    parser.add_argument("--train-features", type=Path)
    parser.add_argument("--validation-features", type=Path)
    parser.add_argument("--model", type=Path, help="Load a previously fitted probe instead of fitting one.")
    parser.add_argument("--save-model", type=Path)
    parser.add_argument("--setting", default="clean", help="Setting name used in the prediction filename.")
    parser.add_argument("--seed", type=int, help="Random seed; defaults to 0 when fitting or the saved model's seed.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/preds"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_archive(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Feature cache not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        missing = FEATURE_KEYS - set(archive.files)
        if missing:
            raise ValueError(f"Feature cache {path} is missing: {', '.join(sorted(missing))}")
        data = {key: archive[key] for key in FEATURE_KEYS}

    if data["features"].ndim != 2 or data["features"].shape[1] == 0:
        raise ValueError(f"Expected a 2D feature matrix in {path}.")
    row_count = len(data["features"])
    if any(len(data[key]) != row_count for key in ROW_KEYS):
        raise ValueError(f"Feature and metadata row counts do not match in {path}.")
    if data["normalized"].shape != () or not bool(data["normalized"].item()):
        raise ValueError(f"Expected L2-normalized features in {path}.")
    if data["model"].shape != () or data["pretrained"].shape != ():
        raise ValueError(f"Model metadata must be scalar values in {path}.")
    if not np.isfinite(data["features"]).all():
        raise ValueError(f"Feature cache contains non-finite values: {path}")
    return data


def frame_for_split(data: dict[str, np.ndarray], split: str) -> tuple[np.ndarray, pd.DataFrame]:
    mask = data["split"].astype(str) == split
    frame = pd.DataFrame(
        {
            "image_id": data["image_id"][mask].astype(str),
            "label": data["label"][mask].astype(np.int64),
            "generator": data["generator"][mask].astype(str),
            "corruption": data["corruption"][mask].astype(str),
        }
    )
    return data["features"][mask].astype(np.float32, copy=False), frame


def validation_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) != 2:
        raise ValueError("Validation features must contain both real and fake labels.")
    candidates = np.concatenate(
        (np.unique(scores), np.asarray([np.nextafter(scores.max(), np.inf)]))
    )
    accuracies = [np.mean((scores >= threshold) == labels) for threshold in candidates]
    return float(candidates[int(np.argmax(accuracies))])


def main() -> None:
    args = parse_args()
    if args.model is not None and args.save_model is not None:
        raise ValueError("Use either --model or --save-model, not both.")

    evaluation_data = load_archive(args.features)
    if not np.isin(evaluation_data["split"].astype(str), ("val", "test")).any():
        raise ValueError("Evaluation feature cache must contain validation or test rows.")
    if args.model is None:
        seed = 0 if args.seed is None else args.seed
        if seed < 0:
            raise ValueError("--seed must be non-negative.")
        train_data = load_archive(args.train_features or args.features)
        validation_data = load_archive(args.validation_features or args.features)
        model_metadata = {
            (data["model"].item(), data["pretrained"].item())
            for data in (train_data, validation_data, evaluation_data)
        }
        if len(model_metadata) != 1:
            raise ValueError("Training and evaluation caches must use the same CLIP model and weights.")
        train_x, train_frame = frame_for_split(train_data, "train")
        val_x, val_frame = frame_for_split(validation_data, "val")
        if not len(train_frame) or not len(val_frame):
            raise ValueError("Training and validation feature caches must contain their respective splits.")
        if len({train_x.shape[1], val_x.shape[1], evaluation_data["features"].shape[1]}) != 1:
            raise ValueError("Training, validation, and evaluation feature dimensions must match.")
        if len(np.unique(train_frame["label"])) != 2:
            raise ValueError("Training features must contain both real and fake labels.")

        classifier = LogisticRegression(max_iter=2000, random_state=seed)
        classifier.fit(train_x, train_frame["label"].to_numpy())
        val_scores = classifier.predict_proba(val_x)[:, list(classifier.classes_).index(1)]
        threshold = validation_threshold(val_frame["label"].to_numpy(), val_scores)

        model_path = args.save_model or Path(f"checkpoints/clip_linear_probe_seed{seed}.joblib")
        if model_path.exists() and not args.overwrite:
            raise FileExistsError(f"Probe already exists: {model_path} (pass --overwrite to replace it)")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "classifier": classifier,
                "threshold": threshold,
                "seed": seed,
                "feature_dim": train_x.shape[1],
                "clip_model": str(train_data["model"].item()),
                "pretrained": str(train_data["pretrained"].item()),
            },
            model_path,
        )
        print(f"Fitted probe; validation accuracy threshold: {threshold:.6f}. Saved to {model_path}.")
    else:
        if not args.model.is_file():
            raise FileNotFoundError(f"Probe not found: {args.model}")
        model = joblib.load(args.model)
        classifier = model["classifier"]
        threshold = float(model["threshold"])
        seed = model["seed"]
        if args.seed is not None and args.seed != seed:
            raise ValueError(f"--seed {args.seed} does not match the saved probe seed {seed}.")
        if (
            evaluation_data["model"].item() != model["clip_model"]
            or evaluation_data["pretrained"].item() != model["pretrained"]
        ):
            raise ValueError("Evaluation cache does not match the CLIP model used to fit this probe.")
        if (
            evaluation_data["model"].item() != model["clip_model"]
            or evaluation_data["pretrained"].item() != model["pretrained"]
        ):
            raise ValueError("Evaluation cache does not match the CLIP model used to fit this probe.")
        if evaluation_data["features"].shape[1] != model["feature_dim"]:
            raise ValueError("Evaluation feature dimension does not match the saved probe.")
        print(f"Loaded probe from {args.model}; validation accuracy threshold: {threshold:.6f}.")

    eval_x, eval_frame = frame_for_split(evaluation_data, "val")
    test_x, test_frame = frame_for_split(evaluation_data, "test")
    eval_x = np.concatenate((eval_x, test_x), axis=0)
    eval_frame = pd.concat((eval_frame, test_frame), ignore_index=True)
    if eval_frame.empty:
        raise ValueError("Evaluation feature cache must contain validation or test rows.")

    positive_class = list(classifier.classes_).index(1)
    eval_frame["seed"] = seed
    eval_frame["score"] = classifier.predict_proba(eval_x)[:, positive_class]
    predictions = eval_frame[
        ["image_id", "generator", "corruption", "seed", "score", "label"]
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"clip_{args.setting}_seed{seed}.csv"
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Prediction file already exists: {output} (pass --overwrite to replace it)")
    predictions.to_csv(output, index=False)
    print(f"Saved {len(predictions):,} predictions to {output}.")


if __name__ == "__main__":
    main()
