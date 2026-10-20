"""Tests for the scene FAISS index. No network and no ViT weights."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# temp-inbox is a holding folder, not a package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scene_embeddings import EMBEDDING_DIM  # noqa: E402
from scene_index import build_scene_index, lookup_scenes  # noqa: E402


def _matrix() -> np.ndarray:
    """Three known 1024-d rows: two axes and their diagonal."""
    rows = np.zeros((3, EMBEDDING_DIM), dtype=np.float32)
    rows[0, 0] = 1
    rows[1, 1] = 1
    rows[2, 0] = 1
    rows[2, 1] = 1
    return rows


def _save_embeddings(directory: Path) -> Path:
    """Write a scene-embeddings npz for the rows from _matrix."""
    path = directory / "embeddings.npz"
    np.savez(
        path,
        embeddings=_matrix(),
        name=np.array(["a.jpg", "b.jpg", "c.jpg"]),
        part=np.array(
            [
                "instapose_img_247k_part_01",
                "instapose_img_247k_part_01",
                "instapose_img_247k_part_02",
            ]
        ),
    )
    return path


def test_lookup_orders_by_cosine_and_keeps_labels(tmp_path: Path) -> None:
    """The nearest row is the query itself, then the diagonal, then the other axis."""
    index_dir = build_scene_index(
        _save_embeddings(tmp_path), tmp_path / "index"
    )
    query = torch.zeros(1, EMBEDDING_DIM)
    query[0, 0] = 3
    hits = lookup_scenes(index_dir, query, k=3)

    assert len(hits) == 1
    assert [hit["name"] for hit in hits[0]] == ["a.jpg", "c.jpg", "b.jpg"]
    assert [hit["part"] for hit in hits[0]] == [
        "instapose_img_247k_part_01",
        "instapose_img_247k_part_02",
        "instapose_img_247k_part_01",
    ]
    scores = [hit["score"] for hit in hits[0]]
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(2**-0.5)
    assert scores[2] == pytest.approx(0.0)
    assert (index_dir / "index.faiss").is_file()
    assert (index_dir / "labels.npz").is_file()


def test_batch_query_returns_one_list_per_row(tmp_path: Path) -> None:
    """Two query rows produce two hit lists in the same order."""
    index_dir = build_scene_index(
        _save_embeddings(tmp_path), tmp_path / "index"
    )
    query = torch.from_numpy(_matrix()[:2])
    hits = lookup_scenes(index_dir, query, k=1)
    assert [row[0]["name"] for row in hits] == ["a.jpg", "b.jpg"]
    assert hits[0][0]["score"] == pytest.approx(1.0)
    assert hits[1][0]["score"] == pytest.approx(1.0)


def test_k_larger_than_the_index_returns_every_scene(tmp_path: Path) -> None:
    """A large k does not invent empty neighbor slots."""
    index_dir = build_scene_index(
        _save_embeddings(tmp_path), tmp_path / "index"
    )
    hits = lookup_scenes(index_dir, torch.from_numpy(_matrix()[:1]), k=10)
    assert len(hits[0]) == 3


def test_missing_field_writes_nothing(tmp_path: Path) -> None:
    """A npz without part is rejected before the index directory is filled."""
    path = tmp_path / "embeddings.npz"
    np.savez(path, embeddings=_matrix(), name=np.array(["a.jpg", "b.jpg", "c.jpg"]))
    output = tmp_path / "index"
    with pytest.raises(ValueError, match="part"):
        build_scene_index(path, output)
    assert not (output / "index.faiss").exists()
    assert not (output / "labels.npz").exists()


def test_wrong_width_writes_nothing(tmp_path: Path) -> None:
    """A matrix that is not 1024 wide is rejected."""
    path = tmp_path / "embeddings.npz"
    np.savez(
        path,
        embeddings=np.ones((2, 8), dtype=np.float32),
        name=np.array(["a.jpg", "b.jpg"]),
        part=np.array(["part_01", "part_01"]),
    )
    output = tmp_path / "index"
    with pytest.raises(ValueError, match="1024"):
        build_scene_index(path, output)
    assert not output.exists()
