"""Build the frozen project dataset from the downloaded GenImage Arrow shards.

Produces, under DATA_ROOT (default: <repo>/data):
    raw/<split>/<generator>/<real|fake>/<id>.<ext>   original bytes, for the shortcut baseline
    processed/<split>/<generator>/<real|fake>/<id>.jpg   224x224, JPEG quality 95
    manifest.csv          one row per image (the shared data contract)
    data_report.md        class balance, raw-image statistics, near-duplicate check
    sample/               small subset with its own manifest, for testing code

Usage:
    python -m src.data.build_dataset
"""

import argparse
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from datasets import Dataset, concatenate_datasets
from PIL import Image
from tqdm import tqdm

DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[2] / "data"))
ARROW_ROOT = DATA_ROOT / "genimage_arrow" / "data"

SEED = 682
IMAGE_SIZE = 224
JPEG_QUALITY = 95
NEAR_DUP_MAX_BITS = 4
LABEL_NAMES = {0: "real", 1: "fake"}

TRAIN_GENERATOR = "stable_diffusion_v_1_4"
TEST_GENERATORS = ["ADM", "BigGAN", "Midjourney"]
QUOTA = {"train": 10_000, "val": 1_000, "test": 2_000}  # per class
CANDIDATE_BUFFER = 1.08


def load_pool(split, generator):
    files = sorted((ARROW_ROOT / split / generator).glob("data-*.arrow"))
    if not files:
        raise FileNotFoundError(f"No arrow shards in {ARROW_ROOT / split / generator}")
    return concatenate_datasets([Dataset.from_file(str(f)) for f in files])


def process_one(args):
    image_bytes, image_path = args
    try:
        img = Image.open(io.BytesIO(image_bytes))
        raw_format = img.format
        raw_width, raw_height = img.size
        raw_mode = img.mode
        img = img.convert("RGB")
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

    w, h = img.size
    scale = IMAGE_SIZE / min(w, h)
    img = img.resize((max(IMAGE_SIZE, round(w * scale)), max(IMAGE_SIZE, round(h * scale))),
                     Image.BICUBIC)
    w, h = img.size
    left, top = (w - IMAGE_SIZE) // 2, (h - IMAGE_SIZE) // 2
    img = img.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return {
        "raw_format": raw_format,
        "raw_width": raw_width,
        "raw_height": raw_height,
        "raw_mode": raw_mode,
        "raw_bytes": len(image_bytes),
        "raw_sha1": hashlib.sha1(image_bytes).hexdigest(),
        "phash": int(str(imagehash.phash(img)), 16),
        "processed_jpeg": buf.getvalue(),
    }


def candidates(pool, label, n, rng):
    idx = np.flatnonzero(np.asarray(pool["label"]) == label)
    rng.shuffle(idx)
    return idx[: int(n * CANDIDATE_BUFFER)]


def run_parallel(pool, indices, desc, workers, batch_size=1000):
    out = []
    with ProcessPoolExecutor(workers) as ex, tqdm(total=len(indices), desc=desc) as bar:
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            rows = pool.select(batch_idx)
            paths = rows["image_path"]
            jobs = zip(rows["image"], paths)
            for i, path, r in zip(batch_idx, paths, ex.map(process_one, jobs, chunksize=16)):
                out.append(dict(r, pool_index=int(i), image_path=path))
                bar.update()
    return out


class NearDupIndex:
    def __init__(self):
        self.hashes = np.empty(0, dtype=np.uint64)
        self.sha1s = set()

    def is_dup(self, rec):
        if rec["raw_sha1"] in self.sha1s:
            return True
        if len(self.hashes) == 0:
            return False
        dist = np.bitwise_count(self.hashes ^ np.uint64(rec["phash"]))
        return bool(dist.min() <= NEAR_DUP_MAX_BITS)

    def add(self, recs):
        self.hashes = np.concatenate([self.hashes, np.array([r["phash"] for r in recs], dtype=np.uint64)])
        self.sha1s.update(r["raw_sha1"] for r in recs)


def take(recs, n, dedup, stats, key):
    chosen = []
    for r in recs:
        if len(chosen) == n:
            break
        if "error" in r:
            stats["decode_errors"] += 1
            continue
        if dedup is not None and dedup.is_dup(r):
            stats[f"near_dups_dropped_{key}"] = stats.get(f"near_dups_dropped_{key}", 0) + 1
            continue
        chosen.append(r)
    if len(chosen) < n:
        raise RuntimeError(f"Only {len(chosen)}/{n} usable images for {key}; increase CANDIDATE_BUFFER")
    return chosen


def write_split(recs, split, generator, label):
    rows = []
    cls = LABEL_NAMES[label]
    for k, r in enumerate(recs):
        image_id = f"{split}_{generator}_{cls}_{k:05d}"
        ext = Path(r["image_path"]).suffix.lower() or ".bin"
        raw_rel = Path("raw", split, generator, cls, image_id + ext)
        proc_rel = Path("processed", split, generator, cls, image_id + ".jpg")
        (DATA_ROOT / proc_rel).parent.mkdir(parents=True, exist_ok=True)
        (DATA_ROOT / raw_rel).parent.mkdir(parents=True, exist_ok=True)
        (DATA_ROOT / proc_rel).write_bytes(r["processed_jpeg"])
        rows.append({
            "image_id": image_id,
            "path": str(proc_rel),
            "label": label,
            "generator": generator,
            "split": split,
            "raw_path": str(raw_rel),
            "raw_format": r["raw_format"],
            "raw_width": r["raw_width"],
            "raw_height": r["raw_height"],
            "raw_bytes": r["raw_bytes"],
            "source_path": r["image_path"],
            "_pool_index": r["pool_index"],
        })
    return rows


def write_raw(df, pools):
    for (split, generator), group in df.groupby(["split", "generator"]):
        pool = pools[("train" if split in ("train", "val") else "test", generator)]
        rows = pool.select(group["_pool_index"].tolist())
        for raw_rel, row in zip(group["raw_path"], rows):
            (DATA_ROOT / raw_rel).write_bytes(row["image"])


def make_sample(df, per_class_train=100, per_class_other=20):
    sample_root = DATA_ROOT / "sample"
    parts = []
    for (split, generator, label), g in df.groupby(["split", "generator", "label"]):
        n = per_class_train if split == "train" else per_class_other
        parts.append(g.head(n))
    sample = pd.concat(parts)
    for col in ("path", "raw_path"):
        for rel in sample[col]:
            dst = sample_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((DATA_ROOT / rel).read_bytes())
    sample.to_csv(sample_root / "manifest.csv", index=False)
    return len(sample)


def write_report(df, stats):
    lines = ["# Data report", "",
             f"Seed {SEED}; images resized (shorter side) and center-cropped to {IMAGE_SIZE}x{IMAGE_SIZE}, "
             f"re-encoded as JPEG quality {JPEG_QUALITY}. Near-duplicates: perceptual hash within "
             f"{NEAR_DUP_MAX_BITS} bits, or identical bytes, of an image already in an earlier split.", "",
             "## Class balance", "",
             df.groupby(["split", "generator", "label"]).size().unstack("label")
               .rename(columns=LABEL_NAMES).to_markdown(), "",
             "## Raw images by split, generator and class", "",
             "Real images should look alike across generators; differences between real and fake here are "
             "the shortcuts that preprocessing removes.", ""]
    raw = df.assign(cls=df["label"].map(LABEL_NAMES)).groupby(["split", "generator", "cls"]).agg(
        n=("image_id", "size"),
        formats=("raw_format", lambda s: ", ".join(f"{k} {v / len(s):.0%}" for k, v in s.value_counts().items())),
        median_width=("raw_width", "median"),
        median_height=("raw_height", "median"),
        median_kb=("raw_bytes", lambda s: round(s.median() / 1024, 1)),
    )
    lines += [raw.to_markdown(), "", "## Cleaning", ""]
    lines += [f"- {k.replace('_', ' ')}: {v}" for k, v in sorted(stats.items())]
    (DATA_ROOT / "data_report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    pools = {("train", TRAIN_GENERATOR): load_pool("train", TRAIN_GENERATOR)}
    for g in TEST_GENERATORS:
        pools[("test", g)] = load_pool("test", g)

    stats = {"decode_errors": 0}
    dedup = NearDupIndex()
    manifest = []

    sd = pools[("train", TRAIN_GENERATOR)]
    sd_recs = {}
    for label in (0, 1):
        idx = candidates(sd, label, QUOTA["train"] + QUOTA["val"], rng)
        sd_recs[label] = run_parallel(sd, idx, f"SD v1.4 {LABEL_NAMES[label]}", args.workers)

    train_recs = {label: take(sd_recs[label], QUOTA["train"], None, stats, "train") for label in (0, 1)}
    for label in (0, 1):
        dedup.add(train_recs[label])
        manifest += write_split(train_recs[label], "train", TRAIN_GENERATOR, label)

    for label in (0, 1):
        used = {r["pool_index"] for r in train_recs[label]}
        rest = [r for r in sd_recs[label] if r["pool_index"] not in used]
        val = take(rest, QUOTA["val"], dedup, stats, "val")
        manifest += write_split(val, "val", TRAIN_GENERATOR, label)
        dedup.add(val)

    for g in TEST_GENERATORS:
        pool = pools[("test", g)]
        for label in (0, 1):
            idx = candidates(pool, label, QUOTA["test"], rng)
            recs = run_parallel(pool, idx, f"{g} {LABEL_NAMES[label]}", args.workers)
            chosen = take(recs, QUOTA["test"], dedup, stats, "test")
            manifest += write_split(chosen, "test", g, label)
            dedup.add(chosen)

    df = pd.DataFrame(manifest)
    print("Writing raw copies...")
    write_raw(df, pools)
    df = df.drop(columns="_pool_index")
    df.to_csv(DATA_ROOT / "manifest.csv", index=False)
    n_sample = make_sample(df)
    write_report(df, stats)

    print(f"\n{len(df)} images -> {DATA_ROOT / 'manifest.csv'}")
    print(f"{n_sample} sample images -> {DATA_ROOT / 'sample'}")
    print(f"Report -> {DATA_ROOT / 'data_report.md'}")
    print(stats)


if __name__ == "__main__":
    main()
