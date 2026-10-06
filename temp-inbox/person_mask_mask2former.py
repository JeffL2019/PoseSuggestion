"""Person masks from Mask2Former Swin-L, COCO instance.

A PyTorch Dataset should yield RGB images. A DataLoader collates them into
a batch and this class is called in the training loop, not inside the Dataset,
so the model is loaded once on the GPU.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

MODEL_ID = "facebook/mask2former-swin-large-coco-instance"
THRESHOLD = 0.5


class Mask2FormerPersonMasker:
    """Mask the person in a batch of RGB images with Mask2Former Swin-L.

    Args:
        threshold: Instance score cutoff. Default 0.5.
        device: 'cuda' or 'cpu'. Uses the GPU when available.

    Call:
        images: DataLoader batch. A list of PIL images or RGB arrays, or a
        float tensor shaped (N, 3, H, W) or (3, H, W). Images in a batch
        must share height and width.

    Returns:
        uint8 array shaped (N, H, W). 255 on the person, 0 elsewhere.
        An image with no person above the cutoff is an all-zero slice.
    """

    def __init__(self, threshold: float = THRESHOLD, device: str | None = None) -> None:
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        self.model = (
            Mask2FormerForUniversalSegmentation
            .from_pretrained(MODEL_ID)
            .to(self.device)
            .eval()
        )
        self.person_id = next(
            int(i) for i, name in self.model.config.id2label.items() if name == "person"
        )

    def __call__(
        self,
        images: list[Image.Image | np.ndarray] | torch.Tensor,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Return a uint8 person mask for each image in the batch."""
        batch = _as_pil_batch(images)
        width, height = batch[0].size
        cutoff = self.threshold if threshold is None else threshold

        inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_instance_segmentation(
            outputs, target_sizes=[(height, width)] * len(batch), threshold=cutoff
        )
        masks = np.zeros((len(batch), height, width), dtype=np.uint8)
        for i, result in enumerate(results):
            if result["segmentation"] is None:
                continue
            instances = result["segmentation"].cpu().numpy()
            for segment in result["segments_info"]:
                if int(segment["label_id"]) == self.person_id:
                    masks[i][instances == segment["id"]] = 255
        return masks


def _as_pil_batch(
    images: list[Image.Image | np.ndarray] | torch.Tensor,
) -> list[Image.Image]:
    if isinstance(images, torch.Tensor):
        if images.ndim == 3:
            images = images.unsqueeze(0)
        arrays = images.detach().cpu().permute(0, 2, 3, 1).numpy()
        if arrays.dtype != np.uint8:
            arrays = arrays.clip(0, 1) * 255 if arrays.max() <= 1 else arrays
            arrays = arrays.astype(np.uint8)
        return [Image.fromarray(frame).convert("RGB") for frame in arrays]
    if isinstance(images, (Image.Image, np.ndarray)):
        images = [images]
    return [
        Image.fromarray(image).convert("RGB") if isinstance(image, np.ndarray) else image.convert("RGB")
        for image in images
    ]