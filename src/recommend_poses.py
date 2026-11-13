from pathlib import Path

import numpy as np

from scene_index import lookup_scenes
from pose_library import PoseLibrary
from greedy_dpp import greedy_dpp


def recommend_poses(query_embedding, library_dir="data/library"):
    library_dir = Path(library_dir)

    # Step 1: Retrieve top 500 backgrounds
    faiss_results = lookup_scenes(
        index_dir=library_dir / "index",
        query=query_embedding,
        k=500
    )[0]

    # Step 2: Load pose library
    library = PoseLibrary(library_dir / "poses.npz")

    valid_hits = []
    pose_vectors = []

    for hit in faiss_results:
        pose = library.get(hit["name"], hit["part"])

        if pose is not None:
            valid_hits.append(hit)
            pose_vectors.append(pose)

    if not valid_hits:
        return []

    # Step 3: Apply Greedy DPP
    scores = np.array(
        [hit["score"] for hit in valid_hits]
    )

    selected_ids = greedy_dpp(
        np.stack(pose_vectors),
        scores,
        top_k=20
    )

    # Step 4: Return selected poses
    return [valid_hits[i] for i in selected_ids]
