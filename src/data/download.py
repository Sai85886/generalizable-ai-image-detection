"""Download the GenImage subsets we need from the nebula/GenImage-arrow mirror.

Training rows in the mirror are shuffled, so a handful of evenly spaced shards gives a
random real/fake mix across all ImageNet classes. Test sets are small enough to fetch whole.

Usage:
    python -m src.data.download                 # everything (~18 GB)
    python -m src.data.download --sd-shards 1   # quick sample: one SD shard + tests
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "nebula/GenImage-arrow"
SD_TRAIN_DIR = "data/train/stable_diffusion_v_1_4"
SD_TRAIN_TOTAL_SHARDS = 189
TEST_GENERATORS = ["ADM", "BigGAN", "Midjourney"]
BUNDLE_META = ["dataset_info.json", "state.json", "bundle_manifest.json", "mapping.json"]

DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[2] / "data"))


def sd_shard_names(n):
    step = SD_TRAIN_TOTAL_SHARDS // n
    return [f"data-{i:05d}-of-{SD_TRAIN_TOTAL_SHARDS:05d}.arrow" for i in range(0, step * n, step)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sd-shards", type=int, default=14,
                        help="number of SD v1.4 train shards (~1,714 images, ~0.5 GB each)")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    patterns = [f"{SD_TRAIN_DIR}/{name}" for name in sd_shard_names(args.sd_shards)]
    patterns += [f"{SD_TRAIN_DIR}/{name}" for name in BUNDLE_META]
    if not args.skip_tests:
        patterns += [f"data/test/{g}/*" for g in TEST_GENERATORS]

    out = DATA_ROOT / "genimage_arrow"
    print(f"Downloading {len(patterns)} patterns to {out}")
    snapshot_download(REPO, repo_type="dataset", allow_patterns=patterns, local_dir=out,
                      max_workers=8)
    print("Done.")


if __name__ == "__main__":
    main()
