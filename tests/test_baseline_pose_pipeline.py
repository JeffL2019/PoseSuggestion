"""Tests for the baseline pose pipeline that do not download a model."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import baseline_pose_pipeline as pipeline
from pose_library import save_pose_library
from scene_index import build_scene_index


class _Masker:
    def __call__(self, images):
        return [np.ones((6, 8), dtype=np.uint8)]


class _Inpainter:
    def __call__(self, batch, masks):
        return {"image": batch["image"], "name": batch["name"], "part": batch["part"]}


class _Embedder:
    def __init__(self, vector):
        self.vector = vector

    def __call__(self, images):
        return self.vector


class _Extractor:
    def __init__(self, pose):
        self.pose = pose
        self.closed = 0

    def start(self, images):
        return images

    def finish(self, job):
        return [self.pose]

    def close(self):
        self.closed += 1


def _library(path):
    rows = [
        ("self.jpg", "part", np.zeros(44, dtype=np.float32)),
        ("near.jpg", "part", np.ones(44, dtype=np.float32)),
        ("far.jpg", "part", np.full(44, 5, dtype=np.float32)),
    ]
    save_pose_library(path, rows)
    matrix = np.eye(3, dtype=np.float32)
    embeddings = path.parent / "embeddings.npz"
    np.savez(
        embeddings,
        embeddings=matrix,
        name=np.array(["self.jpg", "near.jpg", "far.jpg"]),
        part=np.array(["part", "part", "part"]),
    )
    index_dir = build_scene_index(embeddings, path.parent / "index")
    return index_dir, path


def _install(monkeypatch, pose):
    extractor = _Extractor(pose)
    monkeypatch.setattr(
        pipeline,
        "_load_models",
        lambda: (_Masker(), _Inpainter(), _Embedder(torch.eye(3)[:1]), extractor),
    )
    return extractor


def test_a_library_photo_can_be_returned(tmp_path, monkeypatch):
    index_dir, poses = _library(tmp_path / "poses.npz")
    _install(monkeypatch, np.zeros(44, dtype=np.float32))

    nearest, diverse = pipeline.suggest_poses(
        Image.new("RGB", (8, 6)),
        index_dir / "index.faiss",
        index_dir / "labels.npz",
        poses,
        k=3,
        n=2,
    )

    assert nearest["name"] == "self.jpg"
    assert nearest["part"] == "part"
    assert nearest["pose"].shape == (44,)
    assert len(diverse) == 2
    assert {item["name"] for item in diverse} <= {"self.jpg", "near.jpg", "far.jpg"}
    assert all(item["part"] == "part" and item["pose"].shape == (44,) for item in diverse)


def test_skip_photo_drops_that_library_file(tmp_path, monkeypatch):
    index_dir, poses = _library(tmp_path / "poses.npz")
    extractor = _install(monkeypatch, np.zeros(44, dtype=np.float32))

    nearest, diverse = pipeline.suggest_poses(
        Image.new("RGB", (8, 6)),
        index_dir / "index.faiss",
        index_dir / "labels.npz",
        poses,
        k=3,
        n=2,
        skip_photo="self.jpg",
    )

    assert nearest["name"] == "near.jpg"
    assert "self.jpg" not in {item["name"] for item in diverse}
    assert extractor.closed == 1


def test_photo_without_a_person_is_spread_by_background(tmp_path, monkeypatch):
    index_dir, poses = _library(tmp_path / "poses.npz")
    _install(monkeypatch, None)

    nearest, diverse = pipeline.suggest_poses(
        Image.new("RGB", (8, 6)),
        index_dir / "index.faiss",
        index_dir / "labels.npz",
        poses,
        k=3,
        n=2,
    )

    assert nearest is None
    assert len(diverse) == 2
    assert all(item["pose"].shape == (44,) for item in diverse)
