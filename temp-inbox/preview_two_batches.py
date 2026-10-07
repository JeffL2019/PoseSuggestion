"""Save before-and-after figures for two InstaPose batches of 8.

Each photo stays at its own pixel size. The left image is the original. The
right image keeps the original pixels where the person mask is set.

Run from anywhere:

    python temp-inbox/preview_two_batches.py

Figures are written to temp-inbox/mask_previews/batch_1.png and batch_2.png.
Set HF_TOKEN in the environment before running if the Hub asks for one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

from instapose_zip_dataset import instapose_zip_loader
from person_mask_mask2former import Mask2FormerPersonMasker

_BATCHES = 2
_BATCH_SIZE = 8
_GAP = 12
_ROW_GAP = 16
_MARGIN = 16
_BACKGROUND = (232, 232, 232)
_OUTPUT_DIR = _MODULE_DIR / "mask_previews"


def apply_mask(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """Keep the original pixels where the person mask is set."""
    rgb = np.asarray(image.convert("RGB"))
    if mask.shape != rgb.shape[:2]:
        raise ValueError(
            f"Mask shape {mask.shape} does not match image size {image.size}."
        )
    kept = np.zeros_like(rgb)
    kept[mask > 0] = rgb[mask > 0]
    return Image.fromarray(kept)


def compose_batch(
    images: list[Image.Image],
    masks: list[np.ndarray],
) -> Image.Image:
    """Stack each original photo beside its masked photo, at native size."""
    pairs = [
        (image.convert("RGB"), apply_mask(image, mask))
        for image, mask in zip(images, masks, strict=True)
    ]
    row_heights = [before.height for before, _after in pairs]
    row_widths = [before.width + _GAP + after.width for before, after in pairs]
    width = max(row_widths) + 2 * _MARGIN
    height = sum(row_heights) + _ROW_GAP * (len(pairs) - 1) + 2 * _MARGIN
    canvas = Image.new("RGB", (width, height), _BACKGROUND)
    top = _MARGIN
    for (before, after), row_height in zip(pairs, row_heights, strict=True):
        canvas.paste(before, (_MARGIN, top))
        canvas.paste(after, (_MARGIN + before.width + _GAP, top))
        top += row_height + _ROW_GAP
    return canvas


def _close_loader(data_iter: object) -> None:
    """Close the dataset generator so the open zip shard is deleted."""
    fetcher = getattr(data_iter, "_dataset_fetcher", None)
    dataset_iter = getattr(fetcher, "dataset_iter", None)
    close = getattr(dataset_iter, "close", None)
    if close is not None:
        close()


def main() -> None:
    """Mask two batches and write one figure per batch."""
    _OUTPUT_DIR.mkdir(exist_ok=True)
    masker = Mask2FormerPersonMasker()
    data_iter = iter(instapose_zip_loader(batch_size=_BATCH_SIZE))
    try:
        for batch_number in range(1, _BATCHES + 1):
            batch = next(data_iter)
            masks = masker(batch["image"])
            figure = compose_batch(batch["image"], masks)
            path = _OUTPUT_DIR / f"batch_{batch_number}.png"
            figure.save(path)
            sizes = [image.size for image in batch["image"]]
            print(f"saved {path} sizes={sizes}")
    finally:
        _close_loader(data_iter)


if __name__ == "__main__":
    main()
