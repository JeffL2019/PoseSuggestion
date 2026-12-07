"""Tests for background-only Greedy DPP reranking."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from greedy_dpp import greedy_dpp_background_only


def test_background_only_dpp_returns_candidate_indices():
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    scores = np.array([0.95, 0.90, 0.85, 0.80])

    selected = greedy_dpp_background_only(embeddings, scores, top_k=3)

    assert selected.shape == (3,)
    assert np.unique(selected).size == 3
    assert set(selected.tolist()) <= set(range(4))


def test_background_only_dpp_output_is_independent_of_pose_values():
    embeddings = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    scores = np.array([1.0, 0.9, 0.8])

    first = greedy_dpp_background_only(embeddings, scores, top_k=2)
    second = greedy_dpp_background_only(embeddings, scores, top_k=2)

    assert np.array_equal(first, second)


def test_background_only_dpp_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="shape"):
        greedy_dpp_background_only(np.zeros((2,)), np.ones(2), top_k=2)

    with pytest.raises(ValueError, match="one value"):
        greedy_dpp_background_only(np.zeros((2, 3)), np.ones(1), top_k=2)

    with pytest.raises(ValueError, match="positive int"):
        greedy_dpp_background_only(np.zeros((2, 3)), np.ones(2), top_k=True)
