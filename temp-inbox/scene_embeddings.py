"""ViT-L/16 embeddings for inpainted InstaPose scenes.

The input is the batch dict inpainting returns, which is an
:class:`~instapose_zip_dataset.InstaPoseBatch`: ``image``, ``name``, and
``part``. Photos stay at their JPEG size. The real ViT-L/16 weights load
only when :class:`VitL16SceneEmbedder` is constructed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from instapose_zip_dataset import InstaPoseBatch

EMBEDDING_DIM = 1024
VIT_IMAGE_SIZE = 224
RESIZE_SHORTER_SIDE = 242
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SceneEmbedder = Callable[[list[Image.Image]], torch.Tensor]


def _resized_size(width: int, height: int, shorter: int) -> tuple[int, int]:
    """Return the size after matching the shorter side to ``shorter``.

    Args:
        width: Photo width.
        height: Photo height.
        shorter: Length of the shorter side after resizing.

    Returns:
        ``(width, height)`` after the resize. The longer side is truncated
        the way torchvision ``Resize(int)`` truncates it.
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
        A float tensor of shape ``(3, 224, 224)``.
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


def _batch_fields(
    batch: Mapping[str, Any],
) -> tuple[list[Image.Image], list[str], list[str]]:
    """Return ``image``, ``name``, and ``part`` when they align.

    Args:
        batch: One inpainting step.

    Returns:
        The three fields, in that order.

    Raises:
        ValueError: A field is missing, or the three sequences differ in
            length. Raised before any embedding call.
    """
    missing = [
        field for field in ("image", "name", "part") if field not in batch
    ]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            "An inpainted batch must contain image, name, and part. "
            f"Missing {joined}."
        )
    images = batch["image"]
    names = batch["name"]
    parts = batch["part"]
    if len(images) != len(names) or len(images) != len(parts):
        raise ValueError(
            "image, name, and part must be the same length. "
            f"Got {len(images)}, {len(names)}, and {len(parts)}."
        )
    return images, names, parts


def _rows(embedded: torch.Tensor, count: int) -> torch.Tensor:
    """Return a CPU float32 matrix with one 1024-d row per photo.

    Args:
        embedded: Embedder output for one batch.
        count: Photos in that batch.

    Returns:
        A detached CPU tensor of shape ``(count, 1024)``.

    Raises:
        ValueError: ``embedded`` is not that tensor.
    """
    if not isinstance(embedded, torch.Tensor):
        raise ValueError(
            "The embedder must return a float tensor. "
            f"Got {type(embedded).__name__}."
        )
    if embedded.shape != (count, EMBEDDING_DIM):
        raise ValueError(
            "The embedder must return one 1024-d row per photo. "
            f"Got shape {tuple(embedded.shape)} for {count} photos."
        )
    return embedded.detach().to(dtype=torch.float32, device="cpu")


class VitL16SceneEmbedder:
    """ViT-L/16 scene embedder used by InstaPose.

    Loads torchvision ``vit_l_16`` with ``IMAGENET1K_V1``. That is the
    ImageNet-1K ViT-L/16 checkpoint, about 304 million parameters, trained
    at 224x224. Constructing this class downloads those weights.
    ``torchvision`` is imported here so importing this module does not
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
            device: ``cuda``, ``cpu``, or a torch device. CUDA is used when
                it is available and ``device`` is omitted.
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
            Class-token embeddings on CPU, shape ``(len(images), 1024)``.
        """
        if not images:
            return torch.empty(0, EMBEDDING_DIM)
        frames = torch.stack([vit_l16_input(image) for image in images])
        frames = frames.to(self.device)
        with torch.no_grad():
            tokens = self.model(frames)
        return tokens.detach().to(dtype=torch.float32, device="cpu")


def embed_inpainted_scenes(
    batches: Iterable[InstaPoseBatch],
    output_path: str | Path,
    embedder: SceneEmbedder,
) -> Path:
    """Embed each inpainted scene and save the matrix when the stream ends.

    Args:
        batches: Inpainting steps. Each item has ``image``, ``name``, and
            ``part`` lists of equal length. Photos stay at their JPEG size.
            A loader from :func:`instapose_zip_dataset.instapose_zip_loader`
            yields this same dict.
        output_path: ``.npz`` path written after the iterator is exhausted.
            Parent folders are created.
        embedder: Maps one batch of RGB photos to a float tensor of shape
            ``(len(images), 1024)``.

    Returns:
        The path of the written ``.npz``. ``embeddings`` is float32 of
        shape ``(N, 1024)``. ``name`` and ``part`` each have length ``N``.
        Row ``i`` is the embedding of ``name[i]`` from ``part[i]``.

    Raises:
        ValueError: A batch is missing ``image``, ``name``, or ``part``,
            the three lists differ in length, or an embedding matrix does
            not have one 1024-d row per photo. Nothing is written.
    """
    rows: list[torch.Tensor] = []
    names: list[str] = []
    parts: list[str] = []
    for batch in batches:
        images, batch_names, batch_parts = _batch_fields(batch)
        if not images:
            continue
        embedded = _rows(embedder(images), len(images))
        rows.append(embedded)
        names.extend(batch_names)
        parts.extend(batch_parts)
    if rows:
        matrix = torch.cat(rows, dim=0).numpy()
    else:
        matrix = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        embeddings=matrix,
        name=np.asarray(names, dtype=np.str_),
        part=np.asarray(parts, dtype=np.str_),
    )
    return path
