"""
Fills in the masked person with Telea inpainting (OpenCV), leaving only the background.

Telea is the inpainting method used in the InstaPose paper.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image


def telea_inpaint(image: np.ndarray, mask: np.ndarray, radius: float = 3.0) -> np.ndarray:
    """
    Fill in the masked area of one image.

    Args:
        image (np.ndarray): BGR image.
        mask (np.ndarray): Mask where nonzero pixels are filled in.
        radius (float): How far around each pixel Telea looks. Default 3.

    Returns:
        np.ndarray: The filled BGR image.
    """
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
    """
    Fills in the person in every photo of a batch.

    Photos in a batch are filled at the same time and keep their original size.
    """

    def __init__(self, radius: float = 3.0, workers: int | None = None) -> None:
        """
        Args:
            radius (float): How far around each pixel Telea looks. Default 3.
            workers (int): Photos filled at the same time. Defaults to the number of CPU cores.
        """
        self.radius = radius
        self.workers = workers
        if self.workers is None:
            self.workers = os.cpu_count() or 1
        # OpenCV's inpaint can run in parallel threads, so one thread per photo uses every core
        self._pool = ThreadPoolExecutor(max_workers=self.workers)

    def _fill_one(
        self, image_and_mask: tuple[Image.Image, np.ndarray]
    ) -> Image.Image:
        """Fill in one RGB photo."""
        image, mask = image_and_mask
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        painted = telea_inpaint(bgr, mask, self.radius)
        rgb = cv2.cvtColor(painted, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def __call__(self, batch: dict, masks: list[np.ndarray]) -> dict:
        """
        Fill in every photo in a batch.

        Args:
            batch (dict): Batch with image, name, and part lists.
            masks (list[np.ndarray]): One mask per photo. Nonzero pixels are the person.

        Returns:
            dict: The same batch with the filled-in photos, in the same order.
        """
        pairs = zip(batch["image"], masks, strict=True)
        filled = list(self._pool.map(self._fill_one, pairs))
        return {
            "image": filled,
            "name": batch["name"],
            "part": batch["part"],
        }
