"""FAISS cosine index for saved InstaPose scene embeddings.

Reads the npz written by embed_inpainted_scenes. embeddings is float32
of shape (N, width). Row i is the i-th filename from the i-th shard. The
index stores L2-normalized rows in a flat inner-product index, so a lookup
score is cosine similarity. width is whatever the embedder wrote.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import faiss
import numpy as np
import torch

INDEX_FILENAME = "index.faiss"
LABELS_FILENAME = "labels.npz"


class SceneHit(TypedDict):
    """One cosine neighbor of a query embedding.

    Attributes:
        name: Photo filename.
        part: Shard stem for that photo.
        score: Cosine similarity, from -1 to 1.
    """

    name: str
    part: str
    score: float


def _load_embeddings(
    embeddings_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one scene-embeddings npz.

    Args:
        embeddings_path: Path of the file written by embed_inpainted_scenes.

    Returns:
        The embedding matrix, the filenames, and the shard stems.

    Raises:
        ValueError: A required array is missing, the row counts differ, or
            embeddings is not a 2D matrix with at least one row.
    """
    path = Path(embeddings_path)
    with np.load(path) as saved:
        missing = [
            key for key in ("embeddings", "name", "part") if key not in saved
        ]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                "A scene-embeddings file must contain embeddings, name, "
                f"and part. Missing {joined}."
            )
        matrix = np.array(saved["embeddings"], dtype=np.float32, copy=True)
        names = np.array(saved["name"], copy=True)
        parts = np.array(saved["part"], copy=True)
    if matrix.ndim != 2 or matrix.shape[1] < 1:
        raise ValueError(
            "embeddings must have shape (N, width) with a positive width. "
            f"Got {tuple(matrix.shape)}."
        )
    count = matrix.shape[0]
    if count < 1:
        raise ValueError("embeddings must contain at least one row.")
    if names.shape != (count,) or parts.shape != (count,):
        raise ValueError(
            "name and part must each have one entry per embedding row. "
            f"Got name {tuple(names.shape)} and part {tuple(parts.shape)} "
            f"for {count} rows."
        )
    return matrix, names, parts


def build_scene_index(
    embeddings_path: str | Path, output_dir: str | Path
) -> Path:
    """Build a cosine FAISS index and save it with the photo labels.

    Args:
        embeddings_path: The npz from embed_inpainted_scenes.
        output_dir: Directory to create. index.faiss is the index.
            labels.npz holds name and part in index order.

    Returns:
        The output directory. Index id i is the i-th filename from the
        i-th shard.

    Raises:
        ValueError: The npz does not match the scene-embeddings layout.
            Nothing is written.
    """
    matrix, names, parts = _load_embeddings(embeddings_path)
    width = matrix.shape[1]
    # IndexFlatIP returns the inner product. Unit rows make that cosine.
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(width)
    index.add(matrix)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / LABELS_FILENAME,
        name=np.asarray(names, dtype=np.str_),
        part=np.asarray(parts, dtype=np.str_),
    )
    faiss.write_index(index, str(directory / INDEX_FILENAME))
    return directory


def _query_matrix(query: torch.Tensor, width: int) -> np.ndarray:
    """Return embedder rows with the index width.

    Args:
        query: Output of the embedder that built the index, shape
            (queries, width).
        width: Feature length stored in the index.

    Returns:
        A writable float32 array with one query per row.

    Raises:
        ValueError: query is not a tensor of that shape.
    """
    if not isinstance(query, torch.Tensor):
        raise ValueError(
            "query must be the tensor from the embedder that built the index. "
            f"Got {type(query).__name__}."
        )
    matrix = query.detach().to(dtype=torch.float32, device="cpu").numpy()
    matrix = np.array(matrix, copy=True)
    if matrix.ndim != 2 or matrix.shape[1] != width:
        raise ValueError(
            f"query must have shape (queries, {width}). "
            f"Got {tuple(matrix.shape)}."
        )
    return matrix


def lookup_scenes(
    index_dir: str | Path,
    query: torch.Tensor,
    k: int = 5,
) -> list[list[SceneHit]]:
    """Return the nearest saved scenes for each query embedding.

    Args:
        index_dir: Directory written by build_scene_index.
        query: Output of the embedder that built the index, shape
            (queries, width).
        k: Neighbors to return for each query. When k is larger than the
            index, every saved scene is returned.

    Returns:
        One list per query row. Each list is ordered from highest cosine
        similarity to lowest. A hit has name, part, and score.

    Raises:
        ValueError: k is not an integer of at least 1, or query is not an
            embedder tensor whose width matches the index.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be an int. Got {k!r}.")
    if k < 1:
        raise ValueError(f"k must be at least 1. Got {k}.")
    directory = Path(index_dir)
    with np.load(directory / LABELS_FILENAME) as saved:
        names = np.array(saved["name"], copy=True)
        parts = np.array(saved["part"], copy=True)
    index = faiss.read_index(str(directory / INDEX_FILENAME))
    queries = _query_matrix(query, index.d)
    # Same normalization as build_scene_index, so the score stays cosine.
    faiss.normalize_L2(queries)
    neighbor_count = min(k, index.ntotal)
    scores, ids = index.search(queries, neighbor_count)
    hits: list[list[SceneHit]] = []
    for query_scores, query_ids in zip(scores, ids, strict=True):
        row: list[SceneHit] = []
        for score, row_id in zip(query_scores, query_ids, strict=True):
            label = int(row_id)
            row.append(
                {
                    "name": str(names[label]),
                    "part": str(parts[label]),
                    "score": float(score),
                }
            )
        hits.append(row)
    return hits
