"""Materialize test corruptions and write an index for model owners."""

import argparse
import csv
from pathlib import Path

from PIL import Image

from corruptions import CORRUPTIONS, apply_corruption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.csv"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.manifest.open(newline="") as source:
        test_rows = [row for row in csv.DictReader(source) if row["split"] == "test"]
    settings = [name for name in CORRUPTIONS if name != "none"]
    args.output.mkdir(parents=True, exist_ok=True)

    # Publish the index only after every variant has been written.
    pending = args.output / "manifest.csv.tmp"
    with pending.open("w", newline="") as destination:
        writer = csv.DictWriter(
            destination, fieldnames=["image_id", "path", "label", "generator", "split", "corruption"]
        )
        writer.writeheader()
        for index, row in enumerate(test_rows, start=1):
            with Image.open(args.data_root / row["path"]) as source:
                image = source.convert("RGB")
            for setting in settings:
                relative = Path(setting) / Path(row["path"]).with_suffix(".png")
                path = args.output / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                # PNG preserves the transformed pixels without a second JPEG encode.
                apply_corruption(image, setting).save(path, compress_level=1)
                writer.writerow({
                    **{key: row[key] for key in ("image_id", "label", "generator", "split")},
                    "path": relative.as_posix(),
                    "corruption": setting,
                })
            if index % 1000 == 0:
                print(f"Prepared {index:,}/{len(test_rows):,} test images", flush=True)
    pending.replace(args.output / "manifest.csv")
    print(f"Wrote {len(test_rows) * len(settings):,} variants to {args.output}")


if __name__ == "__main__":
    main()
