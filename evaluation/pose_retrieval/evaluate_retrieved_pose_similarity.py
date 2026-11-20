"""
Compare the closest retrieved pose with one random pose from the same scenes.

For each sampled photo, FAISS returns the k nearest scenes. The query photo
is removed. The lowest pose score in that set is compared with the pose
score of one photo drawn at random from that same set. Both photos are
semantic neighbors of the query. A lower pose score is closer.

Usage (from the repository root):
    python evaluation/pose_retrieval/evaluate_retrieved_pose_similarity.py --embeddings data/embeddings.npz --scene-index data/index.faiss --scene-labels data/labels.npz --poses-library data/poses.npz --output-dir data/retrieved_pose_similarity --seed 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pose_similarity import compare_poses
from retrieval import (
    NEIGHBOR_COUNT,
    SAMPLE_COUNT,
    load_random_queries,
    neighbor_pool,
    open_library,
    search_neighbors,
)


def best_and_random(query_pose, poses, rng):
    """
    Score the closest pose and one random pose from the same retrieved set.

    Args:
        query_pose (np.ndarray): The query photo's 44-number pose.
        poses (list[np.ndarray]): Poses of the retrieved neighbors.
        rng (np.random.Generator): Random source.

    Returns:
        tuple: Index and score of the closest pose, then index and score
        of the random pose. Score is mean squared joint distance.
    """
    stacked = np.stack(poses)
    scores = compare_poses(query_pose, stacked).score
    best = int(np.argmin(scores))
    picked = int(rng.integers(0, stacked.shape[0]))
    return best, float(scores[best]), picked, float(scores[picked])


def summarize(best_scores, random_scores):
    """
    Summarize closest-pose scores against random neighbors.

    Args:
        best_scores (np.ndarray): Lowest pose score in each result set.
        random_scores (np.ndarray): Pose score of one random result photo.

    Returns:
        dict: Means and how often the closest pose is strictly closer.
    """
    best_scores = np.asarray(best_scores, dtype=np.float64)
    random_scores = np.asarray(random_scores, dtype=np.float64)
    return {
        "count": int(best_scores.size),
        "best_mean": float(np.mean(best_scores)),
        "random_mean": float(np.mean(random_scores)),
        "mean_difference": float(np.mean(best_scores - random_scores)),
        "best_closer": float(np.mean(best_scores < random_scores)),
    }


def evaluate(
    embeddings_path,
    index_path,
    labels_path,
    poses_path,
    output_dir,
    seed=0,
    count=SAMPLE_COUNT,
    k=NEIGHBOR_COUNT,
):
    """
    Score a random sample and write the summary and scores.

    Args:
        embeddings_path (str | Path): Scene embedding matrix.
        index_path (str | Path): FAISS index.
        labels_path (str | Path): Labels for that index.
        poses_path (str | Path): Pose library.
        output_dir (str | Path): Folder for summary.txt and scores.csv.
        seed (int): Seed for the query sample and the random neighbor.
        count (int): How many query photos to draw.
        k (int): Scenes retrieved per query, including the query itself.

    Returns:
        dict: Summary statistics.
    """
    matrix, names, parts = load_random_queries(embeddings_path, count, seed)
    library = open_library(poses_path)
    label_names, label_parts, scores, row_ids = search_neighbors(
        index_path, labels_path, matrix, k
    )
    rng = np.random.default_rng(seed)
    rows = []
    skipped = 0
    for index in range(matrix.shape[0]):
        query_name = str(names[index])
        query_part = str(parts[index])
        query_pose = library.get(query_name, query_part)
        hits, poses = neighbor_pool(
            label_names,
            label_parts,
            scores[index],
            row_ids[index],
            query_name,
            query_part,
            library,
        )
        if query_pose is None or not hits:
            skipped += 1
            continue
        best, best_score, picked, random_score = best_and_random(
            query_pose, poses, rng
        )
        rows.append(
            {
                "name": query_name,
                "part": query_part,
                "neighbors": len(hits),
                "best": best_score,
                "match_name": hits[best]["name"],
                "match_part": hits[best]["part"],
                "random": random_score,
                "random_name": hits[picked]["name"],
                "random_part": hits[picked]["part"],
            }
        )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if not rows:
        text = "No sampled query had a neighbor pose.\n"
        (directory / "summary.txt").write_text(text, encoding="utf-8")
        print(text, end="")
        return {"count": 0, "skipped": skipped}
    summary = summarize(
        [row["best"] for row in rows],
        [row["random"] for row in rows],
    )
    summary["skipped"] = skipped
    summary["sample_rows"] = int(matrix.shape[0])
    text = _summary_text(summary, k, seed)
    (directory / "summary.txt").write_text(text, encoding="utf-8")
    _write_scores(directory / "scores.csv", rows)
    print(text, end="")
    print(f"Wrote {directory}")
    return summary


def _summary_text(summary, k, seed):
    """Format the similarity statistics."""
    closer = 100 * summary["best_closer"]
    return (
        f"Seed: {seed}\n"
        f"Sampled queries: {summary['sample_rows']}\n"
        f"Queries scored: {summary['count']}\n"
        f"Queries skipped: {summary['skipped']}\n"
        f"FAISS returns {k} scenes. The query photo is removed. The lowest\n"
        "pose score in that set is compared with one photo drawn at random\n"
        "from that same set. Pose score is mean squared joint distance.\n"
        "Lower is closer.\n"
        f"Closest mean: {summary['best_mean']:.6f}\n"
        f"Random neighbor mean: {summary['random_mean']:.6f}\n"
        f"Mean closest minus random: {summary['mean_difference']:.6f}\n"
        f"Closest is strictly closer: {closer:.1f}%\n"
    )


def _write_scores(path, rows):
    """Write one row per scored query."""
    lines = [
        "query_name,query_part,neighbors,closest_score,"
        "match_name,match_part,random_score,random_name,random_part"
    ]
    for row in rows:
        lines.append(
            f"{row['name']},{row['part']},{row['neighbors']},"
            f"{row['best']:.6f},{row['match_name']},{row['match_part']},"
            f"{row['random']:.6f},{row['random_name']},{row['random_part']}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    """Score a seeded sample of five photos."""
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
    """Read paths and the sample seed."""
    parser = argparse.ArgumentParser(
        description="Compare the closest retrieved pose with a random neighbor."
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
