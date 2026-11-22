"""Measure single-image CLIP-plus-linear-probe inference latency."""

import argparse
import csv
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image

from src.clip.clip_utils import (
    default_data_root,
    default_manifest,
    load_clip_model,
    resolve_device,
    synchronize_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=default_manifest())
    parser.add_argument("--root", type=Path, default=default_data_root())
    parser.add_argument("--model", type=Path, default=Path("checkpoints/clip_linear_probe_seed0.joblib"))
    parser.add_argument("--image-id", help="Manifest image to benchmark; defaults to the first test image.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results/clip_latency.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.warmup < 0 or args.runs < 1:
        raise ValueError("--warmup must be non-negative and --runs must be positive.")
    if not args.manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")
    if not args.model.is_file():
        raise FileNotFoundError(f"Probe not found: {args.model}")

    import pandas as pd

    manifest = pd.read_csv(args.manifest)
    required = {"image_id", "path", "split"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")
    if args.image_id:
        sample = manifest.loc[manifest["image_id"].astype(str) == args.image_id]
        if sample.empty:
            raise ValueError(f"Image ID is not in the manifest: {args.image_id}")
        row = sample.iloc[0]
    else:
        test = manifest.loc[manifest["split"] == "test"]
        if test.empty:
            raise ValueError("Manifest has no test image to benchmark.")
        row = test.iloc[0]

    model_info = joblib.load(args.model)
    device = resolve_device(args.device)
    clip_model, preprocess = load_clip_model(
        str(model_info.get("clip_model", "ViT-L-14")),
        str(model_info.get("pretrained", "openai")),
        device,
    )
    classifier = model_info["classifier"]
    image_path = args.root / str(row["path"])
    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not load benchmark image {image_path}: {error}") from error

    def infer() -> float:
        pixels = preprocess(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            features = clip_model.encode_image(pixels).float()
            features = torch.nn.functional.normalize(features, p=2, dim=-1)
            vector = features.cpu().numpy()
        return float(classifier.predict_proba(vector)[0, list(classifier.classes_).index(1)])

    for _ in range(args.warmup):
        infer()
    synchronize_device(device)
    durations = []
    for _ in range(args.runs):
        start = time.perf_counter()
        infer()
        synchronize_device(device)
        durations.append((time.perf_counter() - start) * 1000)

    values = np.asarray(durations)
    result = {
        "image_id": str(row["image_id"]),
        "device": str(device),
        "seed": model_info["seed"],
        "warmup": args.warmup,
        "runs": args.runs,
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "clip_model": str(model_info.get("clip_model", "ViT-L-14")),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.output.exists()
    with args.output.open("a", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=result.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(result)
    print(
        f"Single-image latency ({device}): median {result['median_ms']:.2f} ms, "
        f"mean {result['mean_ms']:.2f} ms, p95 {result['p95_ms']:.2f} ms."
    )


if __name__ == "__main__":
    main()
