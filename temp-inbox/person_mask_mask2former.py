"""Person masks from Mask2Former instance segmentation.

The public entry point takes the image list from an InstaPose batch.
The checkpoint is the tiny COCO instance model,
facebook/mask2former-swin-tiny-coco-instance.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

MODEL_NAME = "facebook/mask2former-swin-tiny-coco-instance"
THRESHOLD = 0.5


def _resize_nearest(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize one mask to a photo without smoothing the edges.

    Args:
        mask: A uint8 mask.
        height: Photo height.
        width: Photo width.

    Returns:
        The mask at the photo size. A mask that already matches is
        returned unchanged.
    """
    if mask.shape == (height, width):
        return mask
    resized = Image.fromarray(mask).resize(
        (width, height), Image.Resampling.NEAREST
    )
    return np.asarray(resized, dtype=np.uint8)


class Mask2FormerPersonMasker:
    """Person masks for an InstaPose image list.

    The weights load once and stay loaded for later calls. Each mask uses
    the size of its own photo, so one call may mix heights and widths.

    Attributes:
        threshold: Instance score cutoff.
        device: cuda or cpu.
    """

    def __init__(
        self,
        threshold: float = THRESHOLD,
        device: str | None = None,
        model_name: str = MODEL_NAME,
    ) -> None:
        """Load a Mask2Former COCO instance checkpoint.

        Constructing this class downloads the weights on first use. The
        default checkpoint is the Swin-Tiny model.

        Args:
            threshold: Instance score cutoff. Defaults to 0.5.
            device: cuda or cpu. The GPU is used when this is omitted
                and CUDA is available.
            model_name: Hugging Face model id, such as
                facebook/mask2former-swin-tiny-coco-instance.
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
        """Return one person mask per image, at that image's size.

        The processor resizes each photo to the network grid. The person
        mask is built on that grid, moved off the GPU, and resized to the
        photo. 255 is the person and 0 is the background.

        Args:
            images: RGB PIL images from an InstaPose batch. Sizes may differ.
            threshold: Score cutoff for this call. Defaults to the cutoff
                stored on this instance.

        Returns:
            One uint8 array per image, shaped (height, width) for that
            photo. An image with no person above the cutoff is all zeros.
        """
        cutoff = self.threshold if threshold is None else threshold
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        # Leave the query masks at the network grid. Passing the photo size
        # upsamples every query on the GPU, which is about 18 GiB for one
        # large photo and stays reserved after the tensor is freed.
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
            for segment in result["segments_info"]:
                if int(segment["label_id"]) == self.person_id:
                    mask[instances == segment["id"]] = 255
            masks.append(_resize_nearest(mask, image.height, image.width))
        return masks
