"""ViT-L/16 embeddings for inpainted InstaPose scenes.

Photos stay at their JPEG size. The real ViT-L/16 weights load only when
VitL16SceneEmbedder is constructed.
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
    """Return the size after matching the shorter side to the given length.

    Args:
        width: Photo width.
        height: Photo height.
        shorter: Length of the shorter side after resizing.

    Returns:
        Width and height after the resize. The longer side is truncated
        the way torchvision Resize does when it is given one integer.
    """
    if width <= height:
        return shorter, int(shorter * height / width)
    return int(shorter * width / height), shorter


def vit_l16_input(image: Image.Image) -> torch.Tensor:
    """Resize, center-crop, and normalize one RGB photo for ViT-L/16.

    The shorter side becomes 242. A 224 square is then taken from the
    center. Channel values use ImageNet mean and standard deviation.
    The photo itself is left at its JPEG size.

    Args:
        image: An RGB photo.

    Returns:
        A float tensor of shape (3, 224, 224).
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
    """ViT-L/16 scene embedder used by InstaPose.

    Loads torchvision vit_l_16 with the IMAGENET1K_V1 weights. That is the
    ImageNet-1K ViT-L/16 checkpoint, about 304 million parameters, trained
    at 224x224. Constructing this class downloads those weights.
    torchvision is imported here so importing this module does not
    require it.

    Each photo is resized on its shorter side to 242, center-cropped to
    224, and normalized with ImageNet mean and standard deviation. The
    returned vector is the 1024-d class token. The 1000-way head is not
    applied.

    Attributes:
        device: Device the network runs on.
        model: The loaded network, with the classification head replaced.
    """

    def __init__(self, device: str | torch.device | None = None) -> None:
        """Load ViT-L/16 ImageNet-1K weights.

        Args:
            device: cuda, cpu, or a torch device. CUDA is used when it is
                available and device is omitted.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        from torchvision.models import ViT_L_16_Weights, vit_l_16

        self.model = vit_l_16(weights=ViT_L_16_Weights.IMAGENET1K_V1)
        # The classification head maps the class token to 1000 logits.
        # Retrieval keeps the 1024-d token itself.
        self.model.heads = torch.nn.Identity()
        self.model.eval()
        self.model.to(self.device)

    def __call__(self, images: list[Image.Image]) -> torch.Tensor:
        """Embed one batch of inpainted scenes.

        Args:
            images: RGB photos at JPEG size. Each is resized inside this
                call.

        Returns:
            Class-token embeddings on CPU, one 1024-d row per photo.
        """
        if not images:
            return torch.empty(0, EMBEDDING_DIM)
        frames = torch.stack([vit_l16_input(image) for image in images])
        frames = frames.to(self.device)
        with torch.no_grad():
            tokens = self.model(frames)
        return tokens.detach().to(dtype=torch.float32, device="cpu")
