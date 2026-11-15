"""
Compare one live pose with the poses from a background lookup.

The poses are already normalized the same way as the library: hips at the
origin, torso length 1, spine upright. This module does not align them
again. compare_poses scores every candidate in one pass and keeps lookup
order, so each row stays aligned with the lookup that produced it.
nearest_poses then returns the closest rows of that result.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from pose_extraction import POSE_DIM

# Joints kept in a library pose. Each joint is one x, y pair.
JOINT_COUNT = POSE_DIM // 2


class PoseComparison(NamedTuple):
    """
    One row per candidate, in the same order as the batch.

    Attributes:
        score (np.ndarray): Shape (N,). Mean squared joint distance, with
            every joint weighted 1. Lower is closer.
        distances (np.ndarray): Shape (N, 22). Distance of each joint, in
            torso lengths.
    """

    score: np.ndarray
    distances: np.ndarray


def compare_poses(query: np.ndarray, candidates: np.ndarray) -> PoseComparison:
    """
    Score one normalized pose against a batch of normalized poses.

    Both sides use the library alignment: hips at the origin, torso length
    1, and the spine upright. The score is the mean squared distance over
    the 22 joints, and every joint has weight 1. A lower score is closer.
    Results stay in candidate order, with one row per lookup pose.

    Args:
        query (np.ndarray): The live pose, shape (44,).
        candidates (np.ndarray): Library poses, shape (N, 44), in the same
            order as the background lookup. Pass one pose as shape (1, 44).

    Returns:
        PoseComparison: Parallel arrays for the whole batch. score has
        shape (N,) and is the mean squared joint distance. distances has
        shape (N, 22) and is each joint's Euclidean distance in torso
        lengths.

    Raises:
        ValueError: query is not shape (44,), or candidates is not shape
        (N, 44).
    """
    query = np.asarray(query)
    candidates = np.asarray(candidates)
    if query.shape != (POSE_DIM,):
        raise ValueError(
            f"query must have shape ({POSE_DIM},). Got {tuple(query.shape)}."
        )
    if candidates.ndim != 2 or candidates.shape[1] != POSE_DIM:
        raise ValueError(
            "candidates must have shape (N, "
            f"{POSE_DIM}). Got {tuple(candidates.shape)}."
        )

    gap = candidates.reshape(-1, JOINT_COUNT, 2) - query.reshape(
        1, JOINT_COUNT, 2
    )
    squared = np.sum(gap * gap, axis=2)
    distances = np.sqrt(squared)
    score = np.mean(squared, axis=1)
    return PoseComparison(score, distances)


def _candidate_count(comparison: PoseComparison) -> int:
    """
    Return how many candidates the comparison describes.

    Args:
        comparison (PoseComparison): Batch result from compare_poses.

    Returns:
        int: The shared row count.

    Raises:
        ValueError: The score and distances describe different candidates.
    """
    score = np.asarray(comparison.score)
    distances = np.asarray(comparison.distances)
    if score.ndim != 1:
        raise ValueError(
            "comparison.score must have shape (N,). "
            f"Got {tuple(score.shape)}."
        )
    count = int(score.shape[0])
    if distances.shape != (count, JOINT_COUNT):
        raise ValueError(
            "comparison.distances must have one distance per joint. "
            f"Got {tuple(distances.shape)} for {count} scores."
        )
    return count


def nearest_poses(comparison: PoseComparison, k: int) -> np.ndarray:
    """
    Return the closest candidates, lowest score first.

    Indices point into the rows of the comparison, and those rows stay
    aligned with the background lookup. An equal score keeps the earlier
    lookup row. Take the score and the joint distances from the comparison
    at these indices.

    Args:
        comparison (PoseComparison): The batch scored by compare_poses.
        k (int): How many poses to return.

    Returns:
        np.ndarray: Shape (m,) indices, closest first. m is the smaller of
        k and the number of candidates.

    Raises:
        ValueError: k is not an int of at least 1, or the comparison
        fields do not describe the same candidates.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be an int. Got {k!r}.")
    if k < 1:
        raise ValueError(f"k must be at least 1. Got {k}.")
    _candidate_count(comparison)
    order = np.argsort(np.asarray(comparison.score), kind="stable")
    return order[:k]
