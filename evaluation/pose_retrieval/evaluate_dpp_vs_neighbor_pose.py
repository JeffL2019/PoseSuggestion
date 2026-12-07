"""
Compare a Greedy DPP pose with a random pose from the same neighbors.

Every scene in the embedding matrix is a query. FAISS returns the k nearest
scenes. The query photo is removed. Greedy DPP keeps n poses from that set.
One pose is drawn from those n, and one pose is drawn from the full neighbor
set. Both are scored against the query pose. Greedy DPP does not choose the
pose closest to the query. Its kernel spreads poses apart and uses the FAISS
score only as a relevance weight. A lower pose score is closer.

The run writes summary.json and scores.csv. summary.json includes the
paired t-test and the sign test.

Usage (from the repository root):
    python evaluation/pose_retrieval/evaluate_dpp_vs_neighbor_pose.py --embeddings data/embeddings.npz --scene-index data/index.faiss --scene-labels data/labels.npz --poses-library data/poses.npz --output-dir data/dpp_pose_similarity --seed 0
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
    "Pose score is the mean squared joint distance from the query pose. "
    "Lower is closer. dpp is one pose drawn from the Greedy DPP subset of "
    "the nearest scenes. neighbor is one pose drawn from that same neighbor "
    "set. dpp_minus_neighbor is the mean of dpp score minus neighbor score. "
    "dpp_closer is the share of scored photos where the dpp score is "
    "strictly lower. p_mean is the one-sided paired t-test for a negative "
    "mean difference. p_sign is the one-sided sign test that the dpp pose "
    "wins more often than half the time. Greedy DPP selects for scene "
    "relevance and pose diversity. It does not select the closest pose."
)
SCORE_FIELDS = (
    "query_name",
    "query_part",
    "neighbors",
    "dpp_score",
    "dpp_name",
    "dpp_part",
    "neighbor_score",
    "neighbor_name",
    "neighbor_part",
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
        seed (int): Seed for the DPP draw and the neighbor draw.
        k (int): Scenes retrieved per query, including the query itself.
        n (int): Poses kept by Greedy DPP.
        batch_rows (int): Embedding rows searched together.

    Returns:
        dict: The summary.json record.
    """
    if k < 1 or n < 1 or batch_rows < 1:
        raise ValueError(
            "k, n, and batch_rows must be positive. "
            f"Got {k}, {n}, and {batch_rows}."
        )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    library = open_library(poses_path)
    label_names, label_parts, index = open_scene_index(index_path, labels_path)
    rng = np.random.default_rng(seed)
    dpp_sum = 0.0
    neighbor_sum = 0.0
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
                    difference = row["dpp_score"] - row["neighbor_score"]
                    dpp_sum += row["dpp_score"]
                    neighbor_sum += row["neighbor_score"]
                    diff_sum += difference
                    diff_sq += difference * difference
                    wins += difference < 0
                    losses += difference > 0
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
        neighbor_sum,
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
    """Score one scene. None when the neighbor set cannot supply n poses."""
    query_pose = library.get(name, part)
    hits, poses = neighbor_pool(
        label_names,
        label_parts,
        scores,
        row_ids,
        name,
        part,
        library,
    )
    if query_pose is None or len(hits) < n:
        return None
    stacked = np.stack(poses)
    selected = greedy_dpp(
        stacked,
        np.array([hit["score"] for hit in hits], dtype=np.float64),
        top_k=n,
    )
    if int(selected.size) < n:
        return None
    neighbor_index = int(rng.integers(0, len(hits)))
    dpp_index = int(selected[int(rng.integers(0, n))])
    distances = compare_poses(
        query_pose,
        np.stack([stacked[dpp_index], stacked[neighbor_index]]),
    ).score
    return {
        "query_name": name,
        "query_part": part,
        "neighbors": len(hits),
        "dpp_score": float(distances[0]),
        "dpp_name": hits[dpp_index]["name"],
        "dpp_part": hits[dpp_index]["part"],
        "neighbor_score": float(distances[1]),
        "neighbor_name": hits[neighbor_index]["name"],
        "neighbor_part": hits[neighbor_index]["part"],
    }


def _summary_record(
    seed,
    k,
    n,
    queries,
    scored,
    skipped,
    dpp_sum,
    neighbor_sum,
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
        "neighbor_mean": None,
        "dpp_minus_neighbor": None,
        "dpp_closer": None,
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
    record["neighbor_mean"] = neighbor_sum / scored
    record["dpp_minus_neighbor"] = diff_sum / scored
    record["dpp_closer"] = wins / scored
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
        record["p_mean"] = 0.0 if mean < 0 else 1.0
        record["ci95_low"] = mean
        record["ci95_high"] = mean
    else:
        t_stat = mean / se
        record["t"] = t_stat
        record["p_mean"] = float(stats.t.cdf(t_stat, df=scored - 1))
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
        description=(
            "Compare a Greedy DPP pose with a random neighbor pose."
        )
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
