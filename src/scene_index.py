"""
Builds and searches the FAISS index of scene vectors.

Each vector is scaled to length 1 before it goes into the index, so the
search score is cosine similarity (the same search the InstaPose paper uses).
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
    """
    One search result.

    Attributes:
        name (str): Photo file name.
        part (str): Zip file the photo came from.
        score (float): Cosine similarity, from -1 to 1. Higher is more similar.
        row (int): Row of the photo in the index.
    """

    name: str
    part: str
    score: float
    row: int


def _load_embeddings(
    embeddings_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load the .npz file saved by embed_inpainted_scenes.

    Args:
        embeddings_path (str | Path): Path to the .npz file.

    Returns:
        tuple: The vectors, the photo names, and their zip file names.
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
    """
    Build the FAISS index and save it with the photo names.

    Args:
        embeddings_path (str | Path): The .npz file from embed_inpainted_scenes.
        output_dir (str | Path): Folder to save index.faiss and labels.npz in.

    Returns:
        Path: The output folder. Row i of the index is photo i in labels.npz.
    """
    matrix, names, parts = _load_embeddings(embeddings_path)
    width = matrix.shape[1]
    # With every vector at length 1, the inner product (IP) equals cosine similarity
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
    """
    Convert query vectors from the encoder into a NumPy array FAISS can search with.

    Args:
        query (torch.Tensor): Encoder output, shape (queries, width).
        width (int): Vector length stored in the index.

    Returns:
        np.ndarray: float32 array with one query per row.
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


def lookup_scene_files(
    index_path: str | Path,
    labels_path: str | Path,
    query: torch.Tensor,
    k: int = 5,
) -> list[list[SceneHit]]:
    """
    Find the most similar library scenes for each query vector.

    The query must come from the same encoder that built the index.

    Args:
        index_path (str | Path): The FAISS index file.
        labels_path (str | Path): The labels file saved with that index.
        query (torch.Tensor): Encoder output, shape (queries, width).
        k (int): Number of results per query. Default 5.

    Returns:
        list[list[SceneHit]]: One list per query, most similar first.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be an int. Got {k!r}.")
    if k < 1:
        raise ValueError(f"k must be at least 1. Got {k}.")
    with np.load(labels_path) as saved:
        names = np.array(saved["name"], copy=True)
        parts = np.array(saved["part"], copy=True)
    index = faiss.read_index(str(index_path))
    queries = _query_matrix(query, index.d)
    # Scale the queries to length 1 as well, so the scores stay cosine similarity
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
                    "row": label,
                }
            )
        hits.append(row)
    return hits


def lookup_scenes(
    index_dir: str | Path,
    query: torch.Tensor,
    k: int = 5,
) -> list[list[SceneHit]]:
    """
    Find the most similar library scenes for each query vector.

    The query must come from the same encoder that built the index.

    Args:
        index_dir (str | Path): Folder saved by build_scene_index.
        query (torch.Tensor): Encoder output, shape (queries, width).
        k (int): Number of results per query. Default 5.

    Returns:
        list[list[SceneHit]]: One list per query, most similar first.
    """
    directory = Path(index_dir)
    return lookup_scene_files(
        directory / INDEX_FILENAME,
        directory / LABELS_FILENAME,
        query,
        k,
    )
