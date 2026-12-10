"""
Suggest poses for one photo with Mask2Former, Telea, and ViT-L/16.

FAISS returns k similar scenes, and Greedy DPP keeps n of them.
With a person in the photo, the closest pose is the retrieved pose nearest
theirs, and DPP spreads the poses apart. With no person, there is no
closest pose, and DPP spreads the backgrounds apart instead.
Each result includes the pose and the library photo's name and part.

Leave skip_photo empty for a new photo. Pass a library file name to drop
that photo. Each library photo has its own file name.

Usage (from the repository root):
    from baseline_pose_pipeline import suggest_poses
    nearest, diverse = suggest_poses(image)
    nearest, diverse = suggest_poses(image, k=200, n=5, skip_photo="photo.jpg")
"""

from __future__ import annotations

import os

# PyTorch and other libraries each ship their own copy of a math library.
# Without this line, loading both stops the program on Windows and macOS.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np

from consts import INDEX_PATH, LABELS_PATH, POSES_PATH
from greedy_dpp import greedy_dpp, greedy_dpp_background_only
from pose_library import PoseLibrary
from pose_similarity import compare_poses
from scene_index import lookup_scene_files

# The baseline index was built with this checkpoint, not the Swin-Tiny default.
MASK_MODEL = "facebook/mask2former-swin-large-coco-instance"


def suggest_poses(
    image,
    scene_index=INDEX_PATH,
    scene_labels=LABELS_PATH,
    poses_library=POSES_PATH,
    k=500,
    n=20,
    skip_photo=None,
):
    """
    Return the closest pose and n diverse poses for one photo.

    Args:
        image (Image.Image): One RGB photo, with or without a person.
        scene_index (str | Path): FAISS index file. Default data/library/index.faiss.
        scene_labels (str | Path): Labels file for that index. Default data/library/labels.npz.
        poses_library (str | Path): Pose library file. Default data/library/poses.npz.
        k (int): How many similar scenes to retrieve. Default 500.
        n (int): How many diverse poses to keep. Default 20.
        skip_photo (str | None): Library file name to drop. Leave empty
            when this photo is not in the library.

    Returns:
        tuple: The closest result (None when there is no person), then the
        diverse results in selection order. Each result is a dict with pose,
        name, and part.
    """
    masker, inpainter, embedder, extractor = _load_models()
    try:
        embedding, query_pose = _scene_and_pose(
            image, masker, inpainter, embedder, extractor
        )
    finally:
        extractor.close()
    hits, poses = _retrieved_poses(
        scene_index,
        scene_labels,
        poses_library,
        embedding,
        k,
        skip_photo,
    )
    if query_pose is None:
        return None, _diverse_backgrounds(scene_index, hits, poses, n)
    return _nearest_and_diverse(query_pose, hits, poses, n)


def _scene_and_pose(image, masker, inpainter, embedder, extractor):
    """Remove any person, encode the background, and read the pose (None if no one is there)."""
    job = extractor.start([image])
    mask = masker([image])[0]
    # An empty mask means no one is in the photo, so the photo is encoded as it is
    if mask.any():
        image = inpainter(
            {"image": [image], "name": ["query"], "part": ["query"]},
            [mask],
        )["image"][0]
    embedding = embedder([image])
    pose = extractor.finish(job)[0]
    return embedding, pose


def _retrieved_poses(
    scene_index,
    scene_labels,
    poses_library,
    embedding,
    k,
    skip_photo,
):
    """Return the retrieved scenes that have a pose, without the skipped photo."""
    library = PoseLibrary(poses_library)
    hits = lookup_scene_files(scene_index, scene_labels, embedding, k)[0]
    kept_hits = []
    kept_poses = []
    for hit in hits:
        if skip_photo is not None and hit["name"] == skip_photo:
            continue
        pose = library.get(hit["name"], hit["part"])
        if pose is None:
            continue
        kept_hits.append(hit)
        kept_poses.append(np.asarray(pose))
    if not kept_hits:
        raise ValueError("None of the retrieved scenes have a pose.")
    return kept_hits, kept_poses


def _nearest_and_diverse(query_pose, hits, poses, n):
    """Pick the closest pose and the Greedy DPP subset."""
    stacked = np.stack(poses)
    scores = np.array([hit["score"] for hit in hits], dtype=np.float64)
    best = int(np.argmin(compare_poses(query_pose, stacked).score))
    nearest = _result(hits[best], poses[best])
    selected = greedy_dpp(stacked, scores, top_k=n)
    diverse = [_result(hits[int(i)], poses[int(i)]) for i in selected]
    return nearest, diverse


def _diverse_backgrounds(scene_index, hits, poses, n):
    """Pick the Greedy DPP subset by background, for a photo with no person."""
    index = faiss.read_index(str(scene_index))
    scenes = np.stack([index.reconstruct(hit["row"]) for hit in hits])
    scores = np.array([hit["score"] for hit in hits], dtype=np.float64)
    selected = greedy_dpp_background_only(scenes, scores, top_k=n)
    return [_result(hits[int(i)], poses[int(i)]) for i in selected]


def _result(hit, pose):
    """One library photo and its pose."""
    return {"pose": pose, "name": hit["name"], "part": hit["part"]}


def _load_models():
    """Load Mask2Former Swin-Large, Telea, ViT-L/16, and MediaPipe."""
    from person_mask_mask2former import Mask2FormerPersonMasker
    from pose_extraction import PoseExtractor
    from scene_embeddings_vitl16 import VitL16SceneEmbedder
    from telea_inpainting import TeleaInpainter

    return (
        Mask2FormerPersonMasker(model_name=MASK_MODEL),
        TeleaInpainter(),
        VitL16SceneEmbedder(),
        PoseExtractor(),
    )
