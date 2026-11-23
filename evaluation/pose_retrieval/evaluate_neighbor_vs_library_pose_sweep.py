"""
Sweep the neighbor-pool size for the neighbor-versus-library pose test.

Every scene in the embedding matrix is a query. FAISS is searched once, at
one past the largest pool, so the query photo can be removed and the rest
stay in nearest-first order. One pose is drawn from the whole library.
For each pool size, one pose is drawn from that many nearest neighbors.
The curve is how often the neighbor pose is closer to the query pose.

The run writes summary.json and curve.csv. curve.csv is one row per pool size.

Usage (from the repository root):
    python evaluation/pose_retrieval/evaluate_neighbor_vs_library_pose_sweep.py --embeddings data/embeddings.npz --scene-index data/index.faiss --scene-labels data/labels.npz --poses-library data/poses.npz --output-dir data/neighbor_pool_sweep --seed 0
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

from pose_similarity import compare_poses
from retrieval import neighbor_pool, open_library, open_scene_index, search_matrix
from evaluate_neighbor_vs_library_pose import random_dataset_pose

BATCH_ROWS = 2048
POOL_SIZES = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
DESCRIPTION = (
    "Every photo in the dataset is the photo being matched. Pose score is "
    "the mean squared joint distance from that person's pose. Lower is "
    "closer. neighbor is one pose drawn from the nearest photos that have "
    "a pose, after the matched photo is removed. library is one other pose "
    "drawn from the whole dataset. neighbor_closer is the share of photos "
    "where the neighbor pose is strictly closer. The same photos and the "
    "same library pose are used at every pool size. A photo is skipped "
    "when it does not have enough neighbors for the largest pool."
)
CURVE_FIELDS = (
    "pool_size",
    "scored",
    "neighbor_mean",
    "library_mean",
    "neighbor_minus_library",
    "neighbor_closer",
    "difference_se",
    "t",
    "p_mean",
    "ci95_low",
    "ci95_high",
    "wins",
    "losses",
    "ties",
    "p_sign",
)


def evaluate(
    embeddings_path,
    index_path,
    labels_path,
    poses_path,
    output_dir,
    seed=0,
    pool_sizes=POOL_SIZES,
    batch_rows=BATCH_ROWS,
):
    """
    Score every scene at each pool size and write the curve.

    Args:
        embeddings_path (str | Path): Scene embedding matrix.
        index_path (str | Path): FAISS index.
        labels_path (str | Path): Labels for that index.
        poses_path (str | Path): Pose library.
        output_dir (str | Path): Folder for summary.json and curve.csv.
        seed (int): Seed for the neighbor draws and the library draw.
        pool_sizes (tuple[int, ...]): Neighbor counts to compare.
        batch_rows (int): Embedding rows searched together.

    Returns:
        dict: The summary.json record.
    """
    sizes = tuple(int(size) for size in pool_sizes)
    if batch_rows < 1 or not sizes or any(size < 1 for size in sizes):
        raise ValueError(
            "batch_rows and every pool size must be positive. "
            f"Got {batch_rows} and {sizes}."
        )
    if len(set(sizes)) != len(sizes):
        raise ValueError(f"Pool sizes must be unique. Got {sizes}.")
    max_pool = max(sizes)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    library = open_library(poses_path)
    label_names, label_parts, index = open_scene_index(index_path, labels_path)
    rng = np.random.default_rng(seed)
    totals = {
        size: {
            "neighbor_sum": 0.0,
            "library_sum": 0.0,
            "diff_sum": 0.0,
            "diff_sq": 0.0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "scored": 0,
        }
        for size in sizes
    }
    skipped = 0
    with np.load(embeddings_path, mmap_mode="r") as saved:
        total = int(saved["embeddings"].shape[0])
        for start in range(0, total, batch_rows):
            stop = min(start + batch_rows, total)
            matrix = np.array(
                saved["embeddings"][start:stop], dtype=np.float32, copy=True
            )
            names = np.array(saved["name"][start:stop], copy=True)
            parts = np.array(saved["part"][start:stop], copy=True)
            scores, row_ids = search_matrix(index, matrix, max_pool + 1)
            for offset in range(stop - start):
                kept = _score_one(
                    library,
                    label_names,
                    label_parts,
                    scores[offset],
                    row_ids[offset],
                    str(names[offset]),
                    str(parts[offset]),
                    sizes,
                    max_pool,
                    rng,
                )
                if kept is None:
                    skipped += 1
                    continue
                for size, pair in kept.items():
                    bucket = totals[size]
                    difference = pair[0] - pair[1]
                    bucket["neighbor_sum"] += pair[0]
                    bucket["library_sum"] += pair[1]
                    bucket["diff_sum"] += difference
                    bucket["diff_sq"] += difference * difference
                    bucket["wins"] += difference < 0
                    bucket["losses"] += difference > 0
                    bucket["ties"] += difference == 0
                    bucket["scored"] += 1
            print(f"Scored through row {stop} of {total}", flush=True)
    curve = [_curve_row(size, totals[size]) for size in sizes]
    record = {
        "description": DESCRIPTION,
        "seed": seed,
        "pool_sizes": list(sizes),
        "queries": total,
        "scored": curve[0]["scored"],
        "skipped": skipped,
        "curve": curve,
    }
    text = json.dumps(record, indent=2) + "\n"
    (directory / "summary.json").write_text(text, encoding="utf-8")
    _write_curve(directory / "curve.csv", curve)
    print(text, end="")
    print(f"Wrote {directory}")
    return record


def _score_one(
    library,
    label_names,
    label_parts,
    scores,
    row_ids,
    name,
    part,
    sizes,
    max_pool,
    rng,
):
    """Score one scene at every pool size. None when the largest pool is short."""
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
    if query_pose is None or len(hits) < max_pool:
        return None
    drawn = random_dataset_pose(library, name, part, rng)
    if drawn is None:
        return None
    distances = compare_poses(
        query_pose, np.stack([np.asarray(pose) for pose in poses[:max_pool]])
    ).score
    library_score = float(
        compare_poses(query_pose, np.asarray(drawn[2])[None, :]).score[0]
    )
    pairs = {}
    for size in sizes:
        picked = int(rng.integers(0, size))
        pairs[size] = (float(distances[picked]), library_score)
    return pairs


def _curve_row(size, bucket):
    """One pool size on the curve. Tests are null when too few pairs exist."""
    scored = bucket["scored"]
    row = {
        "pool_size": size,
        "scored": scored,
        "neighbor_mean": None,
        "library_mean": None,
        "neighbor_minus_library": None,
        "neighbor_closer": None,
        "difference_se": None,
        "t": None,
        "p_mean": None,
        "ci95_low": None,
        "ci95_high": None,
        "wins": bucket["wins"],
        "losses": bucket["losses"],
        "ties": bucket["ties"],
        "p_sign": None,
    }
    if scored == 0:
        return row
    row["neighbor_mean"] = bucket["neighbor_sum"] / scored
    row["library_mean"] = bucket["library_sum"] / scored
    mean = bucket["diff_sum"] / scored
    row["neighbor_minus_library"] = mean
    row["neighbor_closer"] = bucket["wins"] / scored
    decided = bucket["wins"] + bucket["losses"]
    if decided:
        row["p_sign"] = float(
            stats.binomtest(
                bucket["wins"], decided, 0.5, alternative="greater"
            ).pvalue
        )
    if scored < 2:
        return row
    variance = (
        bucket["diff_sq"] - (bucket["diff_sum"] ** 2) / scored
    ) / (scored - 1)
    if variance < 0 and math.isclose(variance, 0.0, abs_tol=1e-12):
        variance = 0.0
    se = math.sqrt(variance / scored)
    row["difference_se"] = se
    if se == 0:
        row["t"] = None
        row["p_mean"] = 0.0 if mean < 0 else 1.0
        row["ci95_low"] = mean
        row["ci95_high"] = mean
        return row
    t_stat = mean / se
    row["t"] = t_stat
    row["p_mean"] = float(stats.t.cdf(t_stat, df=scored - 1))
    half = float(stats.t.ppf(0.975, df=scored - 1) * se)
    row["ci95_low"] = mean - half
    row["ci95_high"] = mean + half
    return row


def _write_curve(path, curve):
    """Write one row per pool size."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=CURVE_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(curve)


def main(argv=None):
    """Score every scene at each neighbor-pool size."""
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
            "Sweep neighbor-pool size for the neighbor-versus-library "
            "pose test."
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
