"""
Compare DPP diversity with a random subset of the same retrieved scenes.

Every scene in the embedding matrix is a query. FAISS returns the k nearest
scenes. The query photo is removed. Greedy DPP keeps n poses from that set.
Their diversity score is the mean pairwise pose distance. The same score is
computed for n photos drawn at random from that same set. A higher score is
more diverse.

The run writes summary.json and scores.csv. summary.json includes the
paired t-test and the sign test.

Usage (from the repository root):
    python evaluation/pose_retrieval/evaluate_dpp_vs_neighbor_diversity.py --embeddings data/embeddings.npz --scene-index data/index.faiss --scene-labels data/labels.npz --poses-library data/poses.npz --output-dir data/retrieved_pose_diversity --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from greedy_dpp import greedy_dpp
from pose_similarity import compare_poses
from retrieval import (
    NEIGHBOR_COUNT,
    neighbor_pool,
    open_library,
    open_scene_index,
    search_matrix,
)

BATCH_ROWS = 2048
DIVERSE_COUNT = 5
DESCRIPTION = (
    "Diversity is the mean pairwise pose distance inside a set of poses. "
    "Higher is more diverse. dpp is the Greedy DPP subset of the nearest "
    "scenes. random is a subset of the same size drawn from that same "
    "neighbor set. dpp_minus_random is the mean of dpp diversity minus "
    "random diversity. dpp_higher is the share of scored photos where the "
    "dpp set is strictly more diverse. p_mean is the one-sided paired "
    "t-test for a positive mean difference. p_sign is the one-sided sign "
    "test that the dpp set is more diverse more often than half the time."
)
SCORE_FIELDS = (
    "query_name",
    "query_part",
    "neighbors",
    "dpp_diversity",
    "random_diversity",
)


def diversity_score(poses):
    """
    Mean pairwise pose distance. Higher means the poses differ more.

    Args:
        poses (np.ndarray): Pose vectors, shape (N, 44).

    Returns:
        float: Mean mean-squared joint distance over the unique pairs.
        Zero when fewer than two poses are present.
    """
    stacked = np.asarray(poses, dtype=np.float64)
    count = int(stacked.shape[0])
    if count < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for index in range(count - 1):
        scores = compare_poses(stacked[index], stacked[index + 1 :]).score
        total += float(np.sum(scores))
        pairs += int(scores.size)
    return total / pairs


def diverse_and_random(poses, scene_scores, n, rng):
    """
    Score the DPP subset and a random subset of the same size.

    Args:
        poses (list[np.ndarray]): Poses of the retrieved neighbors.
        scene_scores (np.ndarray): FAISS cosine score per neighbor.
        n (int): How many poses to keep.
        rng (np.random.Generator): Random source.

    Returns:
        tuple: DPP row indices, their diversity score, and the random
        subset's diversity score.
    """
    stacked = np.stack(poses)
    selected = greedy_dpp(
        stacked, np.asarray(scene_scores, dtype=np.float64), top_k=n
    )
    chosen = [int(index) for index in selected]
    take = rng.choice(stacked.shape[0], size=len(chosen), replace=False)
    return (
        chosen,
        diversity_score(stacked[chosen]),
        diversity_score(stacked[take]),
    )


def evaluate(
    embeddings_path,
    index_path,
    labels_path,
    poses_path,
    output_dir,
    seed=0,
    k=NEIGHBOR_COUNT,
    n=DIVERSE_COUNT,
    batch_rows=BATCH_ROWS,
):
    """
    Score every scene and write summary.json and scores.csv.

    Args:
        embeddings_path (str | Path): Scene embedding matrix.
        index_path (str | Path): FAISS index.
        labels_path (str | Path): Labels for that index.
        poses_path (str | Path): Pose library.
        output_dir (str | Path): Folder for summary.json and scores.csv.
        seed (int): Seed for the random subsets.
        k (int): Scenes retrieved per query, including the query itself.
        n (int): Poses kept by Greedy DPP and by the random draw.
        batch_rows (int): Embedding rows searched together.

    Returns:
        dict: The summary.json record.
    """
    if k < 1 or n < 2 or batch_rows < 1:
        raise ValueError(
            "k and batch_rows must be positive, and n must be at least 2. "
            f"Got {k}, {n}, and {batch_rows}."
        )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    library = open_library(poses_path)
    label_names, label_parts, index = open_scene_index(index_path, labels_path)
    rng = np.random.default_rng(seed)
    dpp_sum = 0.0
    random_sum = 0.0
    diff_sum = 0.0
    diff_sq = 0.0
    wins = 0
    losses = 0
    ties = 0
    scored = 0
    skipped = 0
    with np.load(embeddings_path, mmap_mode="r") as saved:
        total = int(saved["embeddings"].shape[0])
        with (directory / "scores.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=SCORE_FIELDS, lineterminator="\n"
            )
            writer.writeheader()
            for start in range(0, total, batch_rows):
                stop = min(start + batch_rows, total)
                matrix = np.array(
                    saved["embeddings"][start:stop], dtype=np.float32, copy=True
                )
                names = np.array(saved["name"][start:stop], copy=True)
                parts = np.array(saved["part"][start:stop], copy=True)
                scores, row_ids = search_matrix(index, matrix, k)
                for offset in range(stop - start):
                    row = _score_one(
                        library,
                        label_names,
                        label_parts,
                        scores[offset],
                        row_ids[offset],
                        str(names[offset]),
                        str(parts[offset]),
                        n,
                        rng,
                    )
                    if row is None:
                        skipped += 1
                        continue
                    writer.writerow(row)
                    difference = row["dpp_diversity"] - row["random_diversity"]
                    dpp_sum += row["dpp_diversity"]
                    random_sum += row["random_diversity"]
                    diff_sum += difference
                    diff_sq += difference * difference
                    wins += difference > 0
                    losses += difference < 0
                    ties += difference == 0
                    scored += 1
                print(f"Scored through row {stop} of {total}", flush=True)
    record = _summary_record(
        seed,
        k,
        n,
        total,
        scored,
        skipped,
        dpp_sum,
        random_sum,
        diff_sum,
        diff_sq,
        wins,
        losses,
        ties,
    )
    text = json.dumps(record, indent=2) + "\n"
    (directory / "summary.json").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Wrote {directory}")
    return record


def _score_one(
    library, label_names, label_parts, scores, row_ids, name, part, n, rng
):
    """Score one scene. None when the neighbor set has fewer than n poses."""
    hits, poses = neighbor_pool(
        label_names,
        label_parts,
        scores,
        row_ids,
        name,
        part,
        library,
    )
    if len(hits) < n:
        return None
    chosen, dpp_score, random_score = diverse_and_random(
        poses, [hit["score"] for hit in hits], n, rng
    )
    if len(chosen) < n:
        return None
    return {
        "query_name": name,
        "query_part": part,
        "neighbors": len(hits),
        "dpp_diversity": dpp_score,
        "random_diversity": random_score,
    }


def _summary_record(
    seed,
    k,
    n,
    queries,
    scored,
    skipped,
    dpp_sum,
    random_sum,
    diff_sum,
    diff_sq,
    wins,
    losses,
    ties,
):
    """Build the summary.json object. Tests are null when too few pairs exist."""
    record = {
        "description": DESCRIPTION,
        "seed": seed,
        "neighbors_retrieved": k,
        "dpp_count": n,
        "queries": queries,
        "scored": scored,
        "skipped": skipped,
        "dpp_mean": None,
        "random_mean": None,
        "dpp_minus_random": None,
        "dpp_higher": None,
        "difference_se": None,
        "t": None,
        "p_mean": None,
        "ci95_low": None,
        "ci95_high": None,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_sign": None,
    }
    if scored == 0:
        return record
    record["dpp_mean"] = dpp_sum / scored
    record["random_mean"] = random_sum / scored
    record["dpp_minus_random"] = diff_sum / scored
    record["dpp_higher"] = wins / scored
    if scored < 2:
        return record
    variance = (diff_sq - (diff_sum * diff_sum) / scored) / (scored - 1)
    if variance < 0 and math.isclose(variance, 0.0, abs_tol=1e-12):
        variance = 0.0
    se = math.sqrt(variance / scored)
    mean = diff_sum / scored
    record["difference_se"] = se
    if se == 0:
        record["t"] = None
        record["p_mean"] = 0.0 if mean > 0 else 1.0
        record["ci95_low"] = mean
        record["ci95_high"] = mean
    else:
        t_stat = mean / se
        record["t"] = t_stat
        record["p_mean"] = float(stats.t.sf(t_stat, df=scored - 1))
        half = float(stats.t.ppf(0.975, df=scored - 1) * se)
        record["ci95_low"] = mean - half
        record["ci95_high"] = mean + half
    decided = wins + losses
    if decided:
        record["p_sign"] = float(
            stats.binomtest(wins, decided, 0.5, alternative="greater").pvalue
        )
    return record


def main(argv=None):
    """Score every scene in the embedding matrix."""
    args = _parse_args(argv)
    evaluate(
        args.embeddings,
        args.scene_index,
        args.scene_labels,
        args.poses_library,
        args.output_dir,
        args.seed,
    )


def _parse_args(argv):
    """Read paths and the draw seed."""
    parser = argparse.ArgumentParser(
        description="Compare DPP diversity with a random subset of neighbors."
    )
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--scene-index", type=Path, required=True)
    parser.add_argument("--scene-labels", type=Path, required=True)
    parser.add_argument("--poses-library", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
