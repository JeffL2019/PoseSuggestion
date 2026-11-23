"""Tests for retrieved-pose similarity and diversity on a tiny index."""

import csv
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evaluation" / "pose_retrieval"))

from evaluate_dpp_vs_neighbor_diversity import diversity_score, evaluate as evaluate_diversity
from evaluate_dpp_vs_neighbor_pose import evaluate as evaluate_dpp_similarity
from evaluate_neighbor_vs_library_pose_sweep import evaluate as evaluate_pool_sweep
from evaluate_neighbor_vs_library_pose import (
    evaluate as evaluate_similarity,
    random_dataset_pose,
)
from pose_library import PoseLibrary, save_pose_library
from scene_index import build_scene_index


def _pose(scale):
    return np.full(44, scale, dtype=np.float32)


def _library(path):
    rows = [
        ("a.jpg", "part", _pose(0.0)),
        ("b.jpg", "part", _pose(0.1)),
        ("c.jpg", "part", _pose(3.0)),
        ("d.jpg", "part", _pose(8.0)),
    ]
    return save_pose_library(path, rows)


def _embeddings(path):
    matrix = np.eye(4, dtype=np.float32)
    matrix[1] = np.array([0.95, 0.05, 0.0, 0.0], dtype=np.float32)
    np.savez(
        path,
        embeddings=matrix,
        name=np.array(["a.jpg", "b.jpg", "c.jpg", "d.jpg"]),
        part=np.array(["part", "part", "part", "part"]),
    )
    return path


def test_pool_sweep_writes_one_row_per_pool_size(tmp_path):
    embeddings = _embeddings(tmp_path / "embeddings.npz")
    index_dir = build_scene_index(embeddings, tmp_path / "index")
    poses = _library(tmp_path / "poses.npz")

    summary = evaluate_pool_sweep(
        embeddings,
        index_dir / "index.faiss",
        index_dir / "labels.npz",
        poses,
        tmp_path / "out",
        seed=0,
        pool_sizes=(1, 2),
    )

    saved = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    rows = _rows(tmp_path / "out" / "curve.csv")
    assert summary == saved
    assert summary["queries"] == 4
    assert summary["scored"] == 4
    assert summary["skipped"] == 0
    assert [row["pool_size"] for row in summary["curve"]] == [1, 2]
    assert [int(row["pool_size"]) for row in rows] == [1, 2]
    for row in summary["curve"]:
        assert row["scored"] == 4
        assert 0.0 <= row["neighbor_closer"] <= 1.0
        assert row["library_mean"] == pytest.approx(summary["curve"][0]["library_mean"])


def test_spread_poses_score_as_more_diverse_than_copies():
    spread = np.stack([_pose(0.0), _pose(4.0)])
    copies = np.stack([_pose(1.0), _pose(1.0)])

    assert diversity_score(spread) > diversity_score(copies)


def test_dataset_pose_is_another_library_photo(tmp_path):
    library = PoseLibrary(_library(tmp_path / "poses.npz"))
    rng = np.random.default_rng(0)
    seen = set()

    for _ in range(30):
        name, part, _pose_vector = random_dataset_pose(
            library, "a.jpg", "part", rng
        )
        assert (name, part) != ("a.jpg", "part")
        seen.add(name)

    assert seen <= {"b.jpg", "c.jpg", "d.jpg"}
    assert len(seen) > 1


def test_dataset_pose_is_missing_when_the_query_is_the_only_photo(tmp_path):
    path = save_pose_library(
        tmp_path / "poses.npz", [("a.jpg", "part", _pose(0.0))]
    )
    library = PoseLibrary(path)

    assert random_dataset_pose(
        library, "a.jpg", "part", np.random.default_rng(0)
    ) is None


def test_similarity_writes_scores_for_every_scene(tmp_path):
    embeddings = _embeddings(tmp_path / "embeddings.npz")
    index_dir = build_scene_index(embeddings, tmp_path / "index")
    poses = _library(tmp_path / "poses.npz")

    summary = evaluate_similarity(
        embeddings,
        index_dir / "index.faiss",
        index_dir / "labels.npz",
        poses,
        tmp_path / "out",
        seed=0,
        k=3,
    )

    saved = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    rows = _rows(tmp_path / "out" / "scores.csv")
    neighbor = np.array([float(row["neighbor_score"]) for row in rows])
    library = np.array([float(row["library_score"]) for row in rows])
    assert summary == saved
    assert summary["queries"] == 4
    assert summary["scored"] == 4
    assert summary["skipped"] == 0
    assert summary["neighbor_mean"] == pytest.approx(float(np.mean(neighbor)))
    assert summary["library_mean"] == pytest.approx(float(np.mean(library)))
    assert summary["neighbor_minus_library"] == pytest.approx(
        float(np.mean(neighbor - library))
    )
    assert summary["neighbor_closer"] == pytest.approx(
        float(np.mean(neighbor < library))
    )
    assert list(rows[0]) == [
        "query_name",
        "query_part",
        "neighbors",
        "neighbor_score",
        "neighbor_name",
        "neighbor_part",
        "library_score",
        "library_name",
        "library_part",
    ]
    assert {row["query_name"] for row in rows} == {"a.jpg", "b.jpg", "c.jpg", "d.jpg"}
    for row in rows:
        assert (row["library_name"], row["library_part"]) != (
            row["query_name"],
            row["query_part"],
        )
    assert not (tmp_path / "out" / "summary.txt").exists()
    assert not (tmp_path / "out" / "photos.png").exists()


def test_dpp_similarity_scores_every_scene(tmp_path):
    embeddings = _embeddings(tmp_path / "embeddings.npz")
    index_dir = build_scene_index(embeddings, tmp_path / "index")
    poses = _library(tmp_path / "poses.npz")
    args = (
        embeddings,
        index_dir / "index.faiss",
        index_dir / "labels.npz",
        poses,
        tmp_path / "out",
    )

    summary = evaluate_dpp_similarity(*args, seed=0, k=4, n=2)
    saved = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    rows = _rows(tmp_path / "out" / "scores.csv")
    dpp = np.array([float(row["dpp_score"]) for row in rows])
    neighbor = np.array([float(row["neighbor_score"]) for row in rows])

    assert summary == saved
    assert summary["queries"] == 4
    assert summary["scored"] == 4
    assert summary["skipped"] == 0
    assert summary["dpp_mean"] == pytest.approx(float(np.mean(dpp)))
    assert summary["neighbor_mean"] == pytest.approx(float(np.mean(neighbor)))
    gap = float(np.mean(dpp - neighbor))
    assert summary["dpp_minus_neighbor"] == pytest.approx(gap)
    assert 0.0 <= summary["p_mean"] <= 1.0
    assert 0.0 <= summary["p_sign"] <= 1.0
    assert {row["query_name"] for row in rows} == {
        "a.jpg",
        "b.jpg",
        "c.jpg",
        "d.jpg",
    }
    assert not (tmp_path / "out" / "summary.txt").exists()

    short = evaluate_dpp_similarity(
        embeddings,
        index_dir / "index.faiss",
        index_dir / "labels.npz",
        poses,
        tmp_path / "short",
        seed=0,
        k=4,
        n=5,
    )
    assert short["scored"] == 0
    assert short["skipped"] == 4


def test_diversity_writes_scores_for_every_scene(tmp_path):
    embeddings = _embeddings(tmp_path / "embeddings.npz")
    index_dir = build_scene_index(embeddings, tmp_path / "index")
    poses = _library(tmp_path / "poses.npz")

    summary = evaluate_diversity(
        embeddings,
        index_dir / "index.faiss",
        index_dir / "labels.npz",
        poses,
        tmp_path / "out",
        seed=0,
        k=4,
        n=2,
    )

    saved = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    rows = _rows(tmp_path / "out" / "scores.csv")
    dpp = np.array([float(row["dpp_diversity"]) for row in rows])
    random_score = np.array([float(row["random_diversity"]) for row in rows])
    assert summary == saved
    assert summary["queries"] == 4
    assert summary["scored"] == 4
    assert summary["dpp_mean"] == pytest.approx(float(np.mean(dpp)))
    assert summary["random_mean"] == pytest.approx(float(np.mean(random_score)))
    gap = float(np.mean(dpp - random_score))
    assert summary["dpp_minus_random"] == pytest.approx(gap)
    assert 0.0 <= summary["p_mean"] <= 1.0
    assert 0.0 <= summary["p_sign"] <= 1.0
    assert {row["query_name"] for row in rows} == {
        "a.jpg",
        "b.jpg",
        "c.jpg",
        "d.jpg",
    }
    assert not (tmp_path / "out" / "summary.txt").exists()
    assert not (tmp_path / "out" / "photos.png").exists()


def _rows(path):
    """Read a CSV. list() of the first row is the header."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames)
        return [_Ordered(header, record) for record in reader]


class _Ordered(dict):
    """Dict whose list() is the CSV header when it is the first row."""

    def __init__(self, header, values):
        super().__init__(values)
        self._header = header

    def __iter__(self):
        return iter(self._header)


