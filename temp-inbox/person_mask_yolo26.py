"""Person masks from YOLO26 instance segmentation.

The public entry point takes the image list from an InstaPose batch.
The checkpoint is the nano COCO segmentation model, yolo26n-seg.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

MODEL_NAME = "yolo26n-seg.pt"
THRESHOLD = 0.5


class Yolo26PersonMasker:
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
        """Load a YOLO26 segmentation checkpoint.

        Constructing this class downloads the weights on first use. The
        default checkpoint is the nano model.

        Args:
            threshold: Instance score cutoff. Defaults to 0.5.
            device: cuda or cpu. The GPU is used when this is omitted
                and CUDA is available.
            model_name: Weights file, such as yolo26n-seg.pt.
        """
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model_name)
        self.person_id = next(
            class_id
            for class_id, name in self.model.names.items()
            if name == "person"
        )

    def __call__(
        self,
        images: list[Image.Image],
        threshold: float | None = None,
    ) -> list[np.ndarray]:
        """Return one person mask per image, at that image's size.

        Each photo keeps its height and width. 255 is the person and 0 is
        the background. Every person instance above the cutoff is combined
        into that one mask.

        Args:
            images: RGB PIL images from an InstaPose batch. Sizes may differ.
            threshold: Score cutoff for this call. Defaults to the cutoff
                stored on this instance.

        Returns:
            One uint8 array per image, shaped (height, width) for that
            photo. An image with no person above the cutoff is all zeros.
        """
        if not images:
            return []
        cutoff = self.threshold if threshold is None else threshold
        # High-resolution masks match each photo instead of the letterboxed
        # network input. The default predict batch is 1, so pass the loader
        # batch or each photo is a separate forward.
        results = self.model.predict(
            images,
            conf=cutoff,
            classes=[self.person_id],
            device=self.device,
            retina_masks=True,
            verbose=False,
            batch=len(images),
        )
        masks: list[np.ndarray] = []
        for image, result in zip(images, results, strict=True):
            mask = np.zeros((image.height, image.width), dtype=np.uint8)
            if result.masks is not None:
                for instance in result.masks.data.cpu().numpy():
                    if instance.shape != mask.shape:
                        instance = np.array(
                            Image.fromarray(instance).resize(
                                (image.width, image.height),
                                Image.Resampling.NEAREST,
                            )
                        )
                    mask[instance > 0.5] = 255
            masks.append(mask)
        return masks
