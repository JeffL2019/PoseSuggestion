"""
Compare a pose from similar backgrounds with a pose from the library.

Every scene in the embedding matrix is a query. FAISS returns the k nearest
scenes. The query photo is removed. One pose is drawn from that neighbor
set, and one other pose is drawn from the whole pose library. The query
pose should be closer to the neighbor than to the library photo. A lower
pose score is closer.

The run writes summary.json and scores.csv. summary.json is the evidence.
scores.csv is one row per scored photo.

Usage (from the repository root):
    python evaluation/pose_retrieval/evaluate_neighbor_vs_library_pose.py --embeddings data/embeddings.npz --scene-index data/index.faiss --scene-labels data/labels.npz --poses-library data/poses.npz --output-dir data/retrieved_pose_similarity --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pose_similarity import compare_poses
from retrieval import (
    NEIGHBOR_COUNT,
    neighbor_pool,
    open_library,
    open_scene_index,
    search_matrix,
)

BATCH_ROWS = 2048
DESCRIPTION = (
    "Pose score is the mean squared joint distance from the query pose. "
    "Lower is closer. neighbor is one pose drawn from the nearest scenes "
    "after the query photo is removed. library is one other pose drawn "
    "from the whole pose library. neighbor_minus_library is the mean of "
    "neighbor score minus library score. neighbor_closer is the share of "
    "scored photos where the neighbor score is strictly lower."
)
SCORE_FIELDS = (
    "query_name",
    "query_part",
    "neighbors",
    "neighbor_score",
    "neighbor_name",
    "neighbor_part",
    "library_score",
    "library_name",
    "library_part",
)


def random_dataset_pose(library, query_name, query_part, rng):
    """
    Draw one pose from the library, other than the query photo.

    Args:
        library (PoseLibrary): Every saved pose.
        query_name (str): Photo name to leave out.
        query_part (str): Zip name to leave out.
        rng (np.random.Generator): Random source.

    Returns:
        tuple | None: Photo name, zip name, and pose. None when the
        library has no other photo.
    """
    count = int(library.poses.shape[0])
    if count == 0:
        return None
    index = int(rng.integers(0, count))
    name = str(library.names[index])
    part = str(library.parts[index])
    if name == query_name and part == query_part:
        if count == 1:
            return None
        shift = int(rng.integers(0, count - 1))
        index = shift if shift < index else shift + 1
        name = str(library.names[index])
        part = str(library.parts[index])
    return name, part, np.asarray(library.poses[index])


def evaluate(
    embeddings_path,
    index_path,
    labels_path,
    poses_path,
    output_dir,
    seed=0,
    k=NEIGHBOR_COUNT,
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
        seed (int): Seed for the neighbor draw and the library draw.
        k (int): Scenes retrieved per query, including the query itself.
        batch_rows (int): Embedding rows searched together.

    Returns:
        dict: The summary.json record.
    """
    if k < 1 or batch_rows < 1:
        raise ValueError(
            "k and batch_rows must be positive. "
            f"Got {k} and {batch_rows}."
        )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    library = open_library(poses_path)
    label_names, label_parts, index = open_scene_index(index_path, labels_path)
    rng = np.random.default_rng(seed)
    neighbor_sum = 0.0
    library_sum = 0.0
    closer = 0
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
                        rng,
                    )
                    if row is None:
                        skipped += 1
                        continue
                    writer.writerow(row)
                    neighbor_sum += row["neighbor_score"]
                    library_sum += row["library_score"]
                    closer += row["neighbor_score"] < row["library_score"]
                    scored += 1
                print(f"Scored through row {stop} of {total}", flush=True)
    record = _summary_record(
        seed, k, total, scored, skipped, neighbor_sum, library_sum, closer
    )
    text = json.dumps(record, indent=2) + "\n"
    (directory / "summary.json").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Wrote {directory}")
    return record


def _score_one(
    library, label_names, label_parts, scores, row_ids, name, part, rng
):
    """Score one scene. None when it has no pose comparison to make."""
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
    if query_pose is None or not hits:
        return None
    picked = int(rng.integers(0, len(hits)))
    drawn = random_dataset_pose(library, name, part, rng)
    if drawn is None:
        return None
    library_name, library_part, library_pose = drawn
    distances = compare_poses(
        query_pose,
        np.stack([np.asarray(poses[picked]), np.asarray(library_pose)]),
    ).score
    return {
        "query_name": name,
        "query_part": part,
        "neighbors": len(hits),
        "neighbor_score": float(distances[0]),
        "neighbor_name": hits[picked]["name"],
        "neighbor_part": hits[picked]["part"],
        "library_score": float(distances[1]),
        "library_name": library_name,
        "library_part": library_part,
    }


def _summary_record(
    seed, k, queries, scored, skipped, neighbor_sum, library_sum, closer
):
    """Build the summary.json object. Means are null when nothing scored."""
    record = {
        "description": DESCRIPTION,
        "seed": seed,
        "neighbors_retrieved": k,
        "queries": queries,
        "scored": scored,
        "skipped": skipped,
        "neighbor_mean": None,
        "library_mean": None,
        "neighbor_minus_library": None,
        "neighbor_closer": None,
    }
    if scored == 0:
        return record
    record["neighbor_mean"] = neighbor_sum / scored
    record["library_mean"] = library_sum / scored
    record["neighbor_minus_library"] = (neighbor_sum - library_sum) / scored
    record["neighbor_closer"] = closer / scored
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
            "Compare a neighbor pose with a pose from the whole library."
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
