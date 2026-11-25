"""Fit a temporary CLIP probe using seeded, randomly corrupted train views."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.clip.corruption_config import seed_everything
from src.clip.train_clip_probe import frame_for_split, load_archive, validation_threshold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-features", type=Path, default=Path("features/clip_vitl14_clean.npz"))
    parser.add_argument("--augmented-features", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--combine-clean",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Combine clean train rows with the random augmented train views (default: yes).",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed < 0:
        raise ValueError("--seed must be non-negative.")
    seed_everything(args.seed)

    clean = load_archive(args.clean_features)
    augmented = load_archive(args.augmented_features)
    if "seed" not in augmented or int(augmented["seed"].item()) != args.seed:
        raise ValueError("Augmented feature cache seed does not match --seed.")
    if not np.array_equal(clean["model"], augmented["model"]) or not np.array_equal(
        clean["pretrained"], augmented["pretrained"]
    ):
        raise ValueError("Clean and augmented caches must use the same CLIP model and weights.")

    clean_train_x, clean_train = frame_for_split(clean, "train")
    train_x, train = frame_for_split(augmented, "train")
    val_x, val = frame_for_split(clean, "val")
    if len(train) == 0 or len(val) == 0:
        raise ValueError("Augmented train and clean validation features must both be non-empty.")
    if len(np.unique(train["label"])) != 2 or len(np.unique(val["label"])) != 2:
        raise ValueError("Training and validation features must each contain real and fake labels.")
    if clean_train_x.shape[1] != train_x.shape[1] or val_x.shape[1] != train_x.shape[1]:
        raise ValueError("Clean train, augmented train, and validation feature dimensions must match.")

    if args.combine_clean:
        train_x = np.concatenate((clean_train_x, train_x), axis=0)
        train = pd.concat((clean_train, train), ignore_index=True)

    permutation = np.random.default_rng(args.seed).permutation(len(train))
    train_x = train_x[permutation]
    train_labels = train["label"].to_numpy(dtype=np.int64)[permutation]
    classifier = LogisticRegression(max_iter=2000, random_state=args.seed)
    classifier.fit(train_x, train_labels)
    val_scores = classifier.predict_proba(val_x)[:, list(classifier.classes_).index(1)]
    threshold = validation_threshold(val["label"].to_numpy(dtype=np.int64), val_scores)

    output = args.out or Path(
        f"results/tmp/checkpoints/clip_aug_probe_seed{args.seed}.joblib"
    )
    if not output.resolve().is_relative_to((Path("results/tmp")).resolve()):
        raise ValueError("Temporary augmented-probe checkpoints must be saved under results/tmp/.")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Probe already exists: {output} (pass --overwrite to replace it)")
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": classifier,
            "threshold": threshold,
            "seed": args.seed,
            "feature_dim": train_x.shape[1],
            "clip_model": str(clean["model"].item()),
            "pretrained": str(clean["pretrained"].item()),
            "training_mode": "clean_plus_random_augmented" if args.combine_clean else "random_augmented_only",
            "training_examples": len(train),
            "temporary": True,
        },
        output,
    )
    print(
        f"Saved temporary augmented probe to {output}; seed={args.seed}, "
        f"combine_clean={args.combine_clean}, train_rows={len(train)}, "
        f"validation_threshold={threshold:.6f}."
    )


if __name__ == "__main__":
    main()
