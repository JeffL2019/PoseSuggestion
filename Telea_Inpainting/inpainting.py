#!/usr/bin/env python3
"""Remove people from images using Telea fast-marching inpainting.

Standalone companion to main.py; does not change the six exploration steps.

Examples:
    python inpainting.py "/Volumes/T7 Shield/274k" --masks /path/to/masks
    python inpainting.py "/Volumes/T7 Shield/274k" --auto-mask
    python inpainting.py "/Volumes/T7 Shield/274k" --auto-mask --limit 25

Dependencies:
    pip install opencv-python numpy
    # Only for --auto-mask:
    pip install ultralytics

Mask convention for --masks: the same relative file path as the image, but
with a .png extension, under the masks directory. White pixels indicate
regions to remove; black pixels are retained.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def telea_inpaint(image: np.ndarray, mask: np.ndarray, radius: float = 3.0) -> np.ndarray:
    """Return an image inpainted over nonzero mask pixels."""
    if image is None or mask is None:
        raise ValueError("image and mask must not be None")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR image with 3 channels")
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    return cv2.inpaint(image, mask, radius, cv2.INPAINT_TELEA)


class TeleaInpainter:
    """Fill person holes in an InstaPose batch with Telea.

    The call returns image, name, and part. Each photo keeps its JPEG
    size. Nonzero mask pixels are the hole. Photos in one batch are
    filled at the same time.
    """

    def __init__(self, radius: float = 3.0, workers: int | None = None) -> None:
        """Store the Telea radius and how many photos fill at once.

        Args:
            radius: Radius passed to OpenCV Telea. Defaults to 3.
            workers: Photos filled at the same time. Defaults to the
                CPU count.
        """
        self.radius = radius
        self.workers = workers
        if self.workers is None:
            self.workers = os.cpu_count() or 1
        # inpaint releases the GIL, so one thread per photo uses the cores.
        self._pool = ThreadPoolExecutor(max_workers=self.workers)

    def _fill_one(
        self, image_and_mask: tuple[Image.Image, np.ndarray]
    ) -> Image.Image:
        """Return one RGB photo with its hole filled."""
        image, mask = image_and_mask
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        painted = telea_inpaint(bgr, mask, self.radius)
        rgb = cv2.cvtColor(painted, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def __call__(self, batch: dict, masks: list[np.ndarray]) -> dict:
        """Inpaint each photo and keep the batch names in order.

        Args:
            batch: InstaPose batch with image, name, and part lists.
            masks: One 2D mask per photo. Nonzero pixels are the person.

        Returns:
            A dict with image, name, and part. Each image is an RGB PIL
            photo at the source width and height.
        """
        # map keeps the batch order.
        pairs = zip(batch["image"], masks, strict=True)
        filled = list(self._pool.map(self._fill_one, pairs))
        return {
            "image": filled,
            "name": batch["name"],
            "part": batch["part"],
        }


def mask_from_segmentation(model, image: np.ndarray, confidence: float = 0.25) -> np.ndarray:
    """Generate a person mask using an Ultralytics segmentation model."""
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    result = model.predict(source=image, conf=confidence, verbose=False)[0]
    if result.boxes is None or result.masks is None:
        return mask
    classes = result.boxes.cls.cpu().numpy().astype(int)
    for class_id, polygon_list in zip(classes, result.masks.xy):
        if class_id != 0 or len(polygon_list) < 3:  # COCO class 0: person
            continue
        polygon = np.round(polygon_list).astype(np.int32)
        cv2.fillPoly(mask, [polygon], 255)
    return mask


def process_dataset(data_root: Path, output_root: Path, masks_root=None,
                    auto_mask=False, model_name="yolov8n-seg.pt", radius=3.0,
                    dilation=7, confidence=0.25, limit=None, overwrite=False):
    """Process image files recursively while preserving their relative paths."""
    data_root = data_root.resolve()
    output_root = output_root.resolve()
    if not data_root.is_dir():
        raise NotADirectoryError(f"Dataset directory not found: {data_root}")
    if masks_root is not None:
        masks_root = masks_root.resolve()
        if not masks_root.is_dir():
            raise NotADirectoryError(f"Mask directory not found: {masks_root}")
    if masks_root is None and not auto_mask:
        raise ValueError("Provide --masks PATH or --auto-mask to identify people")
    if output_root == data_root:
        raise ValueError("Output directory must differ from the input directory")

    model = None
    if auto_mask:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("Auto masks require: pip install ultralytics") from exc
        model = YOLO(model_name)

    files = sorted(p for p in data_root.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                   and not p.is_relative_to(output_root))
    if limit is not None:
        files = files[:limit]
    print(f"Found {len(files)} image(s)")
    processed = skipped = failed = 0
    for idx, path in enumerate(files, 1):
        relative = path.relative_to(data_root)
        destination = output_root / relative
        if destination.exists() and not overwrite:
            skipped += 1
            continue
        try:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("OpenCV could not read the image")
            if masks_root is not None:
                mask_path = (masks_root / relative).with_suffix(".png")
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise FileNotFoundError(f"Missing mask: {mask_path}")
            else:
                mask = mask_from_segmentation(model, image, confidence)
            if mask.shape != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            mask = np.where(mask > 0, 255, 0).astype(np.uint8)
            if dilation > 0 and np.any(mask):
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation, dilation))
                mask = cv2.dilate(mask, kernel, iterations=1)
            result = telea_inpaint(image, mask, radius)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), result):
                raise OSError(f"Could not save {destination}")
            processed += 1
            print(f"[{idx}/{len(files)}] Saved: {destination}")
        except Exception as exc:
            failed += 1
            print(f"[{idx}/{len(files)}] ERROR {path}: {exc}")
    print(f"Finished: {processed} saved, {skipped} already existed, {failed} failed")
    return processed, skipped, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_root", type=Path, help="Root folder containing dataset images")
    parser.add_argument("--output", type=Path, help="Output folder (default: sibling <dataset>_inpainted)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--masks", type=Path, help="Root folder of person masks (matching relative paths, PNG)")
    source.add_argument("--auto-mask", action="store_true", help="Use YOLO segmentation to generate person masks")
    parser.add_argument("--model", default="yolov8n-seg.pt", help="Ultralytics segmentation weights")
    parser.add_argument("--radius", type=float, default=3.0, help="Telea inpainting radius (default 3)")
    parser.add_argument("--dilation", type=int, default=7, help="Mask dilation kernel size, 0 to disable")
    parser.add_argument("--confidence", type=float, default=0.25, help="Person detection confidence")
    parser.add_argument("--limit", type=int, help="Process only the first N images")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing results")
    args = parser.parse_args()
    if args.radius <= 0 or args.dilation < 0 or (args.dilation > 0 and args.dilation % 2 == 0):
        parser.error("--radius must be positive and --dilation must be 0 or a positive odd integer")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    output = args.output or args.data_root.resolve().with_name(args.data_root.resolve().name + "_inpainted")
    process_dataset(args.data_root, output, args.masks, args.auto_mask,
                    args.model, args.radius, args.dilation, args.confidence,
                    args.limit, args.overwrite)


if __name__ == "__main__":
    main()
