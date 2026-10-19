"""Tests for inpainted-scene embeddings. No network and no ViT weights."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

# temp-inbox is a holding folder, not a package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scene_embeddings import (  # noqa: E402
    EMBEDDING_DIM,
    embed_inpainted_scenes,
    vit_l16_input,
)


class _RecordingEmbedder:
    """Test double that records photo sizes and returns a fixed row shape.

    The row stores width, height, and the top-left red channel so two calls
    on the same photos match. Photos are not resized.
    """

    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []

    def __call__(self, images: list[Image.Image]) -> torch.Tensor:
        self.sizes.extend(image.size for image in images)
        rows = []
        for image in images:
            row = torch.zeros(EMBEDDING_DIM)
            row[0] = float(image.width)
            row[1] = float(image.height)
            row[2] = float(image.getpixel((0, 0))[0])
            rows.append(row)
        return torch.stack(rows)


def test_matrix_keeps_order_and_native_sizes(tmp_path: Path) -> None:
    """Two mixed-size batches become one reloadable matrix in call order."""
    photos = [
        Image.new("RGB", (256, 320), (10, 20, 30)),
        Image.new("RGB", (256, 256), (1, 2, 3)),
        Image.new("RGB", (300, 280), (9, 8, 7)),
    ]
    batches = [
        {
            "image": photos[:2],
            "name": ["a.jpg", "b.jpg"],
            "part": [
                "instapose_img_247k_part_01",
                "instapose_img_247k_part_01",
            ],
        },
        {
            "image": photos[2:],
            "name": ["c.jpg"],
            "part": ["instapose_img_247k_part_02"],
        },
    ]
    embedder = _RecordingEmbedder()
    output = tmp_path / "nested" / "scenes.npz"
    written = embed_inpainted_scenes(batches, output, embedder)

    assert written == output
    saved = np.load(output)
    assert saved["embeddings"].shape == (3, EMBEDDING_DIM)
    assert saved["embeddings"].dtype == np.float32
    assert saved["name"].tolist() == ["a.jpg", "b.jpg", "c.jpg"]
    assert saved["part"].tolist() == [
        "instapose_img_247k_part_01",
        "instapose_img_247k_part_01",
        "instapose_img_247k_part_02",
    ]
    expected = _RecordingEmbedder()(photos)
    np.testing.assert_allclose(saved["embeddings"], expected.numpy())
    assert embedder.sizes == [(256, 320), (256, 256), (300, 280)]


def test_unequal_fields_raise_before_the_embedder(tmp_path: Path) -> None:
    """A batch whose lists differ in length is rejected before embedding."""
    embedder = _RecordingEmbedder()
    batch = {
        "image": [Image.new("RGB", (8, 8), (0, 0, 0))],
        "name": ["a.jpg", "b.jpg"],
        "part": ["instapose_img_247k_part_01"],
    }
    with pytest.raises(ValueError, match="same length"):
        embed_inpainted_scenes([batch], tmp_path / "scenes.npz", embedder)
    assert embedder.sizes == []
    assert not (tmp_path / "scenes.npz").exists()


def test_missing_field_raises_before_the_embedder(tmp_path: Path) -> None:
    """A batch without part is rejected before embedding."""
    embedder = _RecordingEmbedder()
    batch = {
        "image": [Image.new("RGB", (8, 8), (0, 0, 0))],
        "name": ["a.jpg"],
    }
    with pytest.raises(ValueError, match="part"):
        embed_inpainted_scenes([batch], tmp_path / "scenes.npz", embedder)
    assert embedder.sizes == []
    assert not (tmp_path / "scenes.npz").exists()


def test_vit_input_center_crops_a_256_by_320_photo() -> None:
    """A 256x320 photo becomes a 224x224 tensor. The photo stays 256x320.

    The top-left source pixel is outside the center crop, so the tensor's
    top-left stays the background color. This does not construct
    VitL16SceneEmbedder.
    """
    image = Image.new("RGB", (256, 320), (0, 0, 255))
    image.putpixel((0, 0), (255, 0, 0))
    tensor = vit_l16_input(image)

    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert image.size == (256, 320)
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    restored = tensor[:, 0, 0] * std + mean
    blue = torch.tensor([0.0, 0.0, 1.0])
    assert torch.allclose(restored, blue, atol=1e-5)

    solid = Image.new("RGB", (256, 320), (40, 80, 120))
    normalized = vit_l16_input(solid)
    color = (40, 80, 120)
    stats = zip(color, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    for index, (channel, channel_mean, channel_std) in enumerate(stats):
        expected = (channel / 255 - channel_mean) / channel_std
        assert torch.allclose(
            normalized[index], torch.full((224, 224), expected)
        )
