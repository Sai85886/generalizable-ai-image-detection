"""Run the CLIP robustness pipeline on a 100-image stratified smoke slice."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from src.clip.clip_utils import default_data_root, default_manifest
from src.clip.corruption_config import CORRUPTION_CONFIG, output_slug
from src.clip.extract_clip_features import load_manifest, stratified_limit


REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_ROOT = REPO_ROOT / "results" / "tmp" / "smoke"


def run(command: list[str]) -> float:
    start = time.perf_counter()
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    return time.perf_counter() - start


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--limit", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit != 100:
        raise ValueError("This required preflight smoke test must use exactly 100 images.")
    manifest = load_manifest(default_manifest())
    root = default_data_root()
    test_rows = manifest.loc[manifest["split"] == "test"]
    train_rows = manifest.loc[manifest["split"] == "train"]
    test_sample = stratified_limit(test_rows, args.limit, seed=0)
    train_sample = stratified_limit(train_rows, args.limit, seed=0)

    manifest_dir = SMOKE_ROOT / "manifests"
    feature_dir = SMOKE_ROOT / "features"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)
    test_manifest = manifest_dir / "test_100.csv"
    train_manifest = manifest_dir / "train_100.csv"
    test_sample.to_csv(test_manifest, index=False)
    train_sample.to_csv(train_manifest, index=False)

    common = [
        sys.executable,
        "-m",
        "src.clip.extract_clip_features",
        "--root",
        str(root),
        "--device",
        args.device,
        "--batch-size",
        "16",
        "--num-workers",
        "0",
        "--overwrite",
    ]
    clean_features = feature_dir / "clip_test_none_seed0.npz"
    run(
        common
        + [
            "--manifest",
            str(test_manifest),
            "--split",
            "test",
            "--corrupt",
            "none",
            "--seed",
            "0",
            "--out",
            str(clean_features),
        ]
    )

    test_corruption_seconds = 0.0
    corruption_features: dict[str, Path] = {}
    for corruption in CORRUPTION_CONFIG:
        cache = feature_dir / f"clip_test_{output_slug(corruption)}_seed0.npz"
        test_corruption_seconds += run(
            common
            + [
                "--manifest",
                str(test_manifest),
                "--split",
                "test",
                "--corrupt",
                corruption,
                "--seed",
                "0",
                "--out",
                str(cache),
            ]
        )
        corruption_features[corruption] = cache

    augmented_start = time.perf_counter()
    augmented_features = feature_dir / "clip_train_random_seed0.npz"
    run(
        common
        + [
            "--manifest",
            str(train_manifest),
            "--split",
            "train",
            "--corrupt",
            "random",
            "--seed",
            "0",
            "--clean-prob",
            "0.5",
            "--shuffle",
            "--out",
            str(augmented_features),
        ]
    )
    augmented_model = SMOKE_ROOT / "checkpoints" / "clip_aug_probe_seed0.joblib"
    run(
        [
            sys.executable,
            "-m",
            "src.clip.train_augmented_clip_probe",
            "--clean-features",
            "features/clip_vitl14_clean.npz",
            "--augmented-features",
            str(augmented_features),
            "--seed",
            "0",
            "--out",
            str(augmented_model),
            "--overwrite",
        ]
    )
    augmented_train_seconds = time.perf_counter() - augmented_start

    clean_model = REPO_ROOT / "checkpoints" / "clip_linear_probe_seed0.joblib"
    eval_common = [
        sys.executable,
        "-m",
        "src.clip.evaluate_clip_robustness",
        "--clean-features",
        str(clean_features),
        "--seed",
        "0",
        "--output-dir",
        str(SMOKE_ROOT),
        "--overwrite",
    ]
    for model_name, model_path in (("clean", clean_model), ("augmented", augmented_model)):
        for corruption, cache in ((("none", clean_features), *corruption_features.items())):
            run(
                eval_common
                + [
                    "--features",
                    str(cache),
                    "--model",
                    str(model_path),
                    "--model-name",
                    model_name,
                    "--corrupt",
                    corruption,
                ]
            )

    expected_prediction_files = {
        f"clip_{model}_{output_slug(corruption)}_seed0.csv"
        for model in ("clean", "augmented")
        for corruption in ("none", *CORRUPTION_CONFIG)
    }
    prediction_dir = SMOKE_ROOT / "preds"
    missing_predictions = sorted(
        name for name in expected_prediction_files if not (prediction_dir / name).is_file()
    )
    if missing_predictions:
        raise RuntimeError(f"Smoke predictions are missing: {', '.join(missing_predictions)}.")

    test_count = len(test_rows)
    train_count = len(train_rows)
    test_estimate = test_corruption_seconds * test_count / args.limit
    train_estimate = augmented_train_seconds * train_count / args.limit * 3
    print(f"Smoke test passed: {args.limit} manifest test images and {args.limit} manifest train images.")
    print(f"Temporary smoke outputs: {SMOKE_ROOT}")
    print(
        f"Rough MPS estimate for full proposed run ({len(CORRUPTION_CONFIG)} corruptions x test "
        "+ 3 augmented train seeds): "
        f"{(test_estimate + train_estimate) / 3600:.1f} hours "
        f"(excluding final plotting; estimate scales measured 100-image run times)."
    )


if __name__ == "__main__":
    main()
