"""
Encodes each background photo into a 1,024-number vector with ViT-L/16.

This is the scene encoder from the InstaPose paper. The model is torchvision's
ViT-L/16 trained on ImageNet, with its classification layer removed.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

EMBEDDING_DIM = 1024
VIT_IMAGE_SIZE = 224
RESIZE_SHORTER_SIDE = 242
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _resized_size(width: int, height: int, shorter: int) -> tuple[int, int]:
    """
    Get the new size when the shorter side is resized to a given length.

    Args:
        width (int): Photo width.
        height (int): Photo height.
        shorter (int): New length of the shorter side.

    Returns:
        tuple[int, int]: New width and height, rounded down like torchvision's Resize.
    """
    if width <= height:
        return shorter, int(shorter * height / width)
    return int(shorter * width / height), shorter


def vit_l16_input(image: Image.Image) -> torch.Tensor:
    """
    Prepare one photo for ViT-L/16.

    Resizes the shorter side to 242, crops the center 224x224, and normalizes
    with the ImageNet mean and standard deviation.

    Args:
        image (Image.Image): An RGB photo.

    Returns:
        torch.Tensor: Tensor of shape (3, 224, 224).
    """
    rgb = image.convert("RGB")
    resized = rgb.resize(
        _resized_size(rgb.width, rgb.height, RESIZE_SHORTER_SIDE),
        Image.Resampling.BILINEAR,
    )
    left = (resized.width - VIT_IMAGE_SIZE) // 2
    top = (resized.height - VIT_IMAGE_SIZE) // 2
    cropped = resized.crop(
        (left, top, left + VIT_IMAGE_SIZE, top + VIT_IMAGE_SIZE)
    )
    pixels = torch.tensor(np.array(cropped), dtype=torch.float32)
    pixels = pixels.permute(2, 0, 1) / 255
    mean = pixels.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = pixels.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return (pixels - mean) / std


class VitL16SceneEmbedder:
    """
    Turns photos into ViT-L/16 scene vectors.

    The ImageNet weights (about 304 million parameters) download on first use.

    Attributes:
        device (torch.device): Where the model runs.
        model (torch.nn.Module): ViT-L/16 with its classification layer removed.
    """

    def __init__(self, device: str | torch.device | None = None) -> None:
        """
        Load ViT-L/16.

        Args:
            device (str): "cuda" or "cpu". Uses the GPU when one is available.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        from torchvision.models import ViT_L_16_Weights, vit_l_16

        self.model = vit_l_16(weights=ViT_L_16_Weights.IMAGENET1K_V1)
        # Drop the layer that scores 1,000 ImageNet classes and keep the 1,024-number vector before it
        self.model.heads = torch.nn.Identity()
        self.model.eval()
        self.model.to(self.device)

    def __call__(self, images: list[Image.Image]) -> torch.Tensor:
        """
        Encode a batch of photos.

        Args:
            images (list[Image.Image]): RGB photos of any size.

        Returns:
            torch.Tensor: One 1,024-number row per photo, on the CPU.
        """
        if not images:
            return torch.empty(0, EMBEDDING_DIM)
        frames = torch.stack([vit_l16_input(image) for image in images])
        frames = frames.to(self.device)
        with torch.no_grad():
            tokens = self.model(frames)
        return tokens.detach().to(dtype=torch.float32, device="cpu")
