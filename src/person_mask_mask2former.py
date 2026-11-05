"""
Finds the person in each photo with Mask2Former and returns a mask of them.

The default model is the small Swin-Tiny version, which the library build uses.
The InstaPose paper uses the larger Swin-Large version.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

MODEL_NAME = "facebook/mask2former-swin-tiny-coco-instance"
THRESHOLD = 0.5


def _resize_nearest(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    Resize a mask to the photo's size, keeping hard edges.

    Args:
        mask (np.ndarray): A uint8 mask.
        height (int): Photo height.
        width (int): Photo width.

    Returns:
        np.ndarray: The mask at the photo's size.
    """
    if mask.shape == (height, width):
        return mask
    resized = Image.fromarray(mask).resize(
        (width, height), Image.Resampling.NEAREST
    )
    return np.asarray(resized, dtype=np.uint8)


class Mask2FormerPersonMasker:
    """
    Makes person masks for a list of photos.

    The model loads once and is reused for every call. Photos in one call can be different sizes.

    Attributes:
        threshold (float): Minimum confidence for a detection to count.
        device (str): "cuda" or "cpu".
    """

    def __init__(
        self,
        threshold: float = THRESHOLD,
        device: str | None = None,
        model_name: str = MODEL_NAME,
    ) -> None:
        """
        Load the model. The weights download from Hugging Face on first use.

        Args:
            threshold (float): Minimum confidence for a detection to count. Default 0.5.
            device (str): "cuda" or "cpu". Uses the GPU when one is available.
            model_name (str): Hugging Face model, e.g. facebook/mask2former-swin-large-coco-instance.
        """
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = (
            Mask2FormerForUniversalSegmentation
            .from_pretrained(model_name)
            .to(self.device)
            .eval()
        )
        self.person_id = next(
            int(i) for i, name in self.model.config.id2label.items() if name == "person"
        )

    def __call__(
        self,
        images: list[Image.Image],
        threshold: float | None = None,
    ) -> list[np.ndarray]:
        """
        Make one person mask per photo.

        Args:
            images (list[Image.Image]): RGB photos.
            threshold (float): Confidence cutoff for this call only. Uses self.threshold if not given.

        Returns:
            list[np.ndarray]: One mask per photo, at that photo's size.
                255 is the person and 0 is the background. All zeros if no person was found.
        """
        cutoff = self.threshold if threshold is None else threshold
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        # Keep the masks at the model's small size here and resize them later on the CPU.
        # Resizing on the GPU can take about 18 GB of memory for one large photo.
        results = self.processor.post_process_instance_segmentation(
            outputs, threshold=cutoff
        )
        del inputs, outputs
        masks: list[np.ndarray] = []
        for image, result in zip(images, results, strict=True):
            segmentation = result["segmentation"]
            if segmentation is None:
                masks.append(np.zeros((image.height, image.width), dtype=np.uint8))
                continue
            mask = np.zeros(tuple(segmentation.shape), dtype=np.uint8)
            instances = segmentation.detach().cpu().numpy()
            # Mark every pixel that belongs to a detected person
            for segment in result["segments_info"]:
                if int(segment["label_id"]) == self.person_id:
                    mask[instances == segment["id"]] = 255
            masks.append(_resize_nearest(mask, image.height, image.width))
        return masks
