"""Apply the project's test-time corruptions to processed RGB images."""

import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageFilter


JPEG_QUALITIES = (95, 75, 50, 30)
BLUR_SIGMAS = (1, 2, 3)
RESIZE_FACTORS = (0.5, 0.25)
CORRUPTIONS = (
    "none",
    *(f"jpeg_{quality}" for quality in JPEG_QUALITIES),
    *(f"blur_{sigma}" for sigma in BLUR_SIGMAS),
    *(f"resize_{factor:g}" for factor in RESIZE_FACTORS),
)


def apply_corruption(image, setting):
    """Return a corrupted copy at the input dimensions."""
    if setting not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption {setting!r}. Choose from {CORRUPTIONS}")

    image = image.convert("RGB")
    if setting == "none":
        return image
    if setting.startswith("jpeg"):
        quality = int(setting.removeprefix("jpeg_"))
        # Decode the encoded bytes so the returned pixels contain JPEG artifacts.
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                return compressed.copy()
    if setting.startswith("blur"):
        sigma = int(setting.removeprefix("blur_"))
        return image.filter(ImageFilter.GaussianBlur(radius=sigma))

    # Restore the original dimensions after discarding fine image detail.
    factor = float(setting.removeprefix("resize_"))
    reduced_size = tuple(max(1, round(length * factor)) for length in image.size)
    reduced = image.resize(reduced_size, Image.Resampling.BICUBIC)
    return reduced.resize(image.size, Image.Resampling.BICUBIC)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("setting", choices=CORRUPTIONS)
    parser.add_argument("output", type=Path, help="PNG path for the preview image")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("Use a .png output path to preserve the resulting pixels")

    with Image.open(args.image) as image:
        apply_corruption(image, args.setting).save(args.output, format="PNG")


if __name__ == "__main__":
    main()
