"""
Compare DPP diversity with a random subset of the same retrieved scenes.

For each sampled photo, FAISS returns the k nearest scenes. The query photo
is removed. Greedy DPP keeps n poses from that set. Their diversity score
is the mean pairwise pose distance. The same score is computed for n photos
drawn at random from that same set. A higher score is more diverse.

Usage (from the repository root):
    python evaluation/pose_retrieval/evaluate_retrieved_pose_diversity.py --embeddings data/embeddings.npz --scene-index data/index.faiss --scene-labels data/labels.npz --poses-library data/poses.npz --output-dir data/retrieved_pose_diversity --seed 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from greedy_dpp import greedy_dpp
from pose_similarity import compare_poses
from retrieval import (
    NEIGHBOR_COUNT,
    SAMPLE_COUNT,
    load_random_queries,
    neighbor_pool,
    open_library,
    search_neighbors,
)

DIVERSE_COUNT = 5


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
        tuple: DPP row indices, their diversity score, random row indices,
        and the random subset's diversity score.
    """
    stacked = np.stack(poses)
    selected = greedy_dpp(
        stacked, np.asarray(scene_scores, dtype=np.float64), top_k=n
    )
    chosen = [int(index) for index in selected]
    take_count = len(chosen)
    take = rng.choice(stacked.shape[0], size=take_count, replace=False)
    random_rows = [int(index) for index in take]
    return (
        chosen,
        diversity_score(stacked[chosen]),
        random_rows,
        diversity_score(stacked[random_rows]),
    )


def summarize(diverse_scores, random_scores):
    """
    Summarize DPP diversity against random subsets.

    Args:
        diverse_scores (np.ndarray): Diversity of each DPP subset.
        random_scores (np.ndarray): Diversity of each random subset.

    Returns:
        dict: Means and how often the DPP subset is strictly more diverse.
    """
    diverse_scores = np.asarray(diverse_scores, dtype=np.float64)
    random_scores = np.asarray(random_scores, dtype=np.float64)
    return {
        "count": int(diverse_scores.size),
        "diverse_mean": float(np.mean(diverse_scores)),
        "random_mean": float(np.mean(random_scores)),
        "mean_difference": float(np.mean(diverse_scores - random_scores)),
        "diverse_higher": float(np.mean(diverse_scores > random_scores)),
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
    n=DIVERSE_COUNT,
):
    """
    Score a random sample and write the summary and scores.

    Args:
        embeddings_path (str | Path): Scene embedding matrix.
        index_path (str | Path): FAISS index.
        labels_path (str | Path): Labels for that index.
        poses_path (str | Path): Pose library.
        output_dir (str | Path): Folder for summary.txt and scores.csv.
        seed (int): Seed for the query sample and the random subsets.
        count (int): How many query photos to draw.
        k (int): Scenes retrieved per query, including the query itself.
        n (int): Poses kept by Greedy DPP and by the random draw.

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
        hits, poses = neighbor_pool(
            label_names,
            label_parts,
            scores[index],
            row_ids[index],
            query_name,
            query_part,
            library,
        )
        if len(hits) < n:
            skipped += 1
            continue
        chosen, diverse_score, random_rows, random_score = diverse_and_random(
            poses, [hit["score"] for hit in hits], n, rng
        )
        rows.append(
            {
                "name": query_name,
                "part": query_part,
                "neighbors": len(hits),
                "diverse_score": diverse_score,
                "random_score": random_score,
                "diverse": [hits[item] for item in chosen],
                "random": [hits[item] for item in random_rows],
            }
        )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if not rows:
        text = f"No sampled query had {n} neighbor poses.\n"
        (directory / "summary.txt").write_text(text, encoding="utf-8")
        print(text, end="")
        return {"count": 0, "skipped": skipped}
    summary = summarize(
        [row["diverse_score"] for row in rows],
        [row["random_score"] for row in rows],
    )
    summary["skipped"] = skipped
    summary["sample_rows"] = int(matrix.shape[0])
    text = _summary_text(summary, k, n, seed)
    (directory / "summary.txt").write_text(text, encoding="utf-8")
    _write_scores(directory / "scores.csv", rows)
    print(text, end="")
    print(f"Wrote {directory}")
    return summary


def _summary_text(summary, k, n, seed):
    """Format the diversity statistics."""
    higher = 100 * summary["diverse_higher"]
    return (
        f"Seed: {seed}\n"
        f"Sampled queries: {summary['sample_rows']}\n"
        f"Queries scored: {summary['count']}\n"
        f"Queries skipped: {summary['skipped']}\n"
        f"FAISS returns {k} scenes. The query photo is removed. Greedy DPP\n"
        f"keeps {n} poses from that set. Diversity is the mean pairwise pose\n"
        "distance. Higher is more diverse. The random score uses the same\n"
        "number of photos drawn from that same set.\n"
        f"DPP mean: {summary['diverse_mean']:.6f}\n"
        f"Random mean: {summary['random_mean']:.6f}\n"
        f"Mean DPP minus random: {summary['mean_difference']:.6f}\n"
        f"DPP is strictly more diverse: {higher:.1f}%\n"
    )


def _write_scores(path, rows):
    """Write one row per scored query and its chosen photos."""
    lines = [
        "query_name,query_part,neighbors,dpp_diversity,random_diversity,"
        "set,rank,name,part"
    ]
    for row in rows:
        for label, hits in (("dpp", row["diverse"]), ("random", row["random"])):
            for rank, hit in enumerate(hits, start=1):
                lines.append(
                    f"{row['name']},{row['part']},{row['neighbors']},"
                    f"{row['diverse_score']:.6f},{row['random_score']:.6f},"
                    f"{label},{rank},{hit['name']},{hit['part']}"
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
