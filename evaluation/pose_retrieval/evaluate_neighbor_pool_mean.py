"""
Mean pose difference to the nearest scenes, by how many scenes are included.

Every embedded photo is a query. FAISS is searched once, at one past the
largest pool, so the query photo can be removed and the rest stay in
nearest-first order. For each pool size, the photo's value is the mean
score of that many nearest poses. The curve is the mean of those photo
values, with a 95% confidence interval across photos.

Separately, every saved pose is compared with every other saved pose.
That photo-level mean is the random-photo sample. The dashed line is the
mean of those samples.

The run writes summary.json and curve.csv. curve.csv is one row per pool
size. It does not draw a figure.

Usage (from the repository root):
    python evaluation/pose_retrieval/evaluate_neighbor_pool_mean.py --embeddings data/embeddings.npz --scene-index data/index.faiss --scene-labels data/labels.npz --poses-library data/poses.npz --output-dir data/neighbor_pool_mean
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

from pose_similarity import JOINT_COUNT, compare_poses
from retrieval import neighbor_pool, open_library, open_scene_index, search_matrix

BATCH_ROWS = 2048
POOL_SIZES = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
DESCRIPTION = (
    "Pose score is the mean squared joint distance. Lower is closer. "
    "For each pool size, a photo's value is the mean score of that many "
    "nearest photos that have a pose, after the query photo is removed. "
    "The neighbor mean is the mean of those photo values. A photo is "
    "skipped for the curve when it has no pose or fewer posed neighbors "
    "than the largest pool, and the same photos are used at every pool "
    "size. The random-photo value of a saved pose is its mean score "
    "against every other saved pose. The random-photo mean is the mean "
    "of those values, over every photo that has a pose."
)
CURVE_FIELDS = (
    "pool_size",
    "scored",
    "neighbor_mean",
    "neighbor_se",
    "neighbor_ci95_low",
    "neighbor_ci95_high",
    "random_photo_mean",
    "random_photo_se",
    "random_photo_ci95_low",
    "random_photo_ci95_high",
    "random_photo_scored",
)


def evaluate(
    embeddings_path,
    index_path,
    labels_path,
    poses_path,
    output_dir,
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
    random_photo = _random_photo_summary(library.poses)
    label_names, label_parts, index = open_scene_index(index_path, labels_path)
    totals = {
        size: {"sum": 0.0, "sq": 0.0, "scored": 0} for size in sizes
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
                )
                if kept is None:
                    skipped += 1
                    continue
                for size, metric in kept.items():
                    bucket = totals[size]
                    bucket["sum"] += metric
                    bucket["sq"] += metric * metric
                    bucket["scored"] += 1
            print(f"Scored through row {stop} of {total}", flush=True)
    curve = [
        _curve_row(size, totals[size], random_photo) for size in sizes
    ]
    record = {
        "description": DESCRIPTION,
        "pool_sizes": list(sizes),
        "queries": total,
        "scored": curve[0]["scored"],
        "skipped": skipped,
        "random_photo_scored": random_photo["scored"],
        "random_photo_mean": random_photo["mean"],
        "random_photo_se": random_photo["se"],
        "random_photo_ci95_low": random_photo["ci95_low"],
        "random_photo_ci95_high": random_photo["ci95_high"],
        "curve": curve,
    }
    text = json.dumps(record, indent=2) + "\n"
    (directory / "summary.json").write_text(text, encoding="utf-8")
    _write_curve(directory / "curve.csv", curve)
    print(text, end="")
    print(f"Wrote {directory}")
    return record


def _random_photo_summary(poses):
    """Mean score of each saved pose against every other saved pose."""
    poses = np.asarray(poses, dtype=np.float64)
    count = int(poses.shape[0])
    if count < 2:
        raise ValueError(
            "The random-photo mean needs at least two poses. "
            f"Got {count}."
        )
    coordinate_sum = poses.sum(axis=0)
    coordinate_sq = np.square(poses).sum(axis=0)
    pair_sum = (
        count * np.square(poses)
        - 2.0 * poses * coordinate_sum
        + coordinate_sq
    ).sum(axis=1)
    samples = pair_sum / ((count - 1) * JOINT_COUNT)
    mean, se, low, high = _mean_interval(
        float(samples.sum()), float(np.square(samples).sum()), count
    )
    return {
        "scored": count,
        "mean": mean,
        "se": se,
        "ci95_low": low,
        "ci95_high": high,
    }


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
):
    """Mean neighbor score at every pool size. None when the pool is short."""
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
    distances = compare_poses(
        query_pose, np.stack([np.asarray(pose) for pose in poses[:max_pool]])
    ).score
    return {
        size: float(np.mean(distances[:size])) for size in sizes
    }


def _curve_row(size, bucket, random_photo):
    """One pool size on the curve."""
    scored = bucket["scored"]
    mean, se, low, high = _mean_interval(
        bucket["sum"], bucket["sq"], scored
    )
    return {
        "pool_size": size,
        "scored": scored,
        "neighbor_mean": mean,
        "neighbor_se": se,
        "neighbor_ci95_low": low,
        "neighbor_ci95_high": high,
        "random_photo_mean": random_photo["mean"],
        "random_photo_se": random_photo["se"],
        "random_photo_ci95_low": random_photo["ci95_low"],
        "random_photo_ci95_high": random_photo["ci95_high"],
        "random_photo_scored": random_photo["scored"],
    }


def _mean_interval(total, total_sq, count):
    """Mean, standard error, and 95% Student-t interval. None when empty."""
    if count == 0:
        return None, None, None, None
    mean = total / count
    if count < 2:
        return mean, None, mean, mean
    variance = (total_sq - (total ** 2) / count) / (count - 1)
    if variance < 0 and math.isclose(variance, 0.0, abs_tol=1e-12):
        variance = 0.0
    se = math.sqrt(variance / count)
    if se == 0:
        return mean, se, mean, mean
    half = float(stats.t.ppf(0.975, df=count - 1) * se)
    return mean, se, mean - half, mean + half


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
    )


def _parse_args(argv):
    """Read paths."""
    parser = argparse.ArgumentParser(
        description=(
            "Mean pose difference to the nearest scenes, by pool size, "
            "with the mean difference to every other photo."
        )
    )
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--scene-index", type=Path, required=True)
    parser.add_argument("--scene-labels", type=Path, required=True)
    parser.add_argument("--poses-library", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
