"""Load a seeded sample of scenes and their nearest library neighbors."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pose_library import PoseLibrary

SAMPLE_COUNT = 5
NEIGHBOR_COUNT = 200


def load_random_queries(embeddings_path, count, seed):
    """
    Load a random set of rows from the scene embedding matrix.

    Args:
        embeddings_path (str | Path): .npz with embeddings, name, and part.
        count (int): How many rows to load.
        seed (int): Seed for the row draw.

    Returns:
        tuple: Vectors, photo names, and zip names.
    """
    rng = np.random.default_rng(seed)
    with np.load(embeddings_path, mmap_mode="r") as saved:
        total = int(saved["embeddings"].shape[0])
        chosen = rng.choice(total, size=min(count, total), replace=False)
        matrix = np.array(saved["embeddings"][chosen], dtype=np.float32, copy=True)
        names = np.array(saved["name"][chosen], copy=True)
        parts = np.array(saved["part"][chosen], copy=True)
    return matrix, names, parts


def open_scene_index(index_path, labels_path):
    """
    Load the FAISS index and the photo name of each row.

    Args:
        index_path (str | Path): index.faiss.
        labels_path (str | Path): labels.npz saved with that index.

    Returns:
        tuple: Label names, label zip names, and the open index.
    """
    with np.load(labels_path) as saved:
        names = np.array(saved["name"], copy=True)
        parts = np.array(saved["part"], copy=True)
    index = faiss.read_index(str(index_path))
    return names, parts, index


def search_matrix(index, matrix, k):
    """
    Return cosine scores and row ids for each query vector.

    Args:
        index (faiss.Index): Index built from the same vectors.
        matrix (np.ndarray): Query vectors, shape (rows, width).
        k (int): How many scenes to return per query.

    Returns:
        tuple: Scores and label row ids, one row per query.
    """
    if matrix.shape[1] != index.d:
        raise ValueError(
            "Query width must match the index. "
            f"Got {matrix.shape[1]} and index width {index.d}."
        )
    queries = np.array(matrix, dtype=np.float32, copy=True)
    faiss.normalize_L2(queries)
    neighbor_count = min(k, index.ntotal)
    return index.search(queries, neighbor_count)


def search_neighbors(index_path, labels_path, matrix, k):
    """
    Search the FAISS index for the nearest scenes of each query.

    Args:
        index_path (str | Path): index.faiss.
        labels_path (str | Path): labels.npz saved with that index.
        matrix (np.ndarray): Query vectors, shape (rows, width).
        k (int): How many scenes to return per query.

    Returns:
        tuple: Label names, label zip names, scores, and label row ids.
    """
    names, parts, index = open_scene_index(index_path, labels_path)
    scores, row_ids = search_matrix(index, matrix, k)
    return names, parts, scores, row_ids


def neighbor_pool(
    label_names,
    label_parts,
    scores,
    row_ids,
    query_name,
    query_part,
    library,
):
    """
    Pair each retrieved scene with its pose, leaving out the query photo.

    Args:
        label_names (np.ndarray): Photo name for every index row.
        label_parts (np.ndarray): Zip name for every index row.
        scores (np.ndarray): Cosine similarity for one query's hits.
        row_ids (np.ndarray): Index row of each hit. Negative means no hit.
        query_name (str): Photo name of the query scene.
        query_part (str): Zip name of the query scene.
        library (PoseLibrary): Pose lookup.

    Returns:
        tuple: Hits as dicts, and pose vectors in the same order.
    """
    hits = []
    poses = []
    for score, row_id in zip(scores, row_ids):
        row_id = int(row_id)
        if row_id < 0:
            continue
        name = str(label_names[row_id])
        part = str(label_parts[row_id])
        if name == query_name and part == query_part:
            continue
        pose = library.get(name, part)
        if pose is None:
            continue
        hits.append({"name": name, "part": part, "score": float(score)})
        poses.append(np.asarray(pose))
    return hits, poses


def open_library(poses_path):
    """Return the pose library."""
    return PoseLibrary(poses_path)


