"""
Builds the scene library and the pose library in one pass over the InstaPose photos.

Steps, following the InstaPose paper:
    1. Mask the person with Mask2Former (Swin-Large)
    2. Fill in the person with Telea
    3. Encode the background with ViT-L/16
    4. Save all vectors and build a FAISS index
At the same time, MediaPipe finds the pose in each original photo for the pose library.

Photos are processed one batch at a time while they stream from Hugging Face.
The first run downloads the Mask2Former and ViT-L/16 weights.

Usage (from the repository root):
    python src/build_library.py

Results:
    data/library/embeddings.npz    One vector per photo, with its name and zip file
    data/library/index/            The FAISS index and photo names
    data/library/poses.npz         One 44-number pose per photo, with its name and zip file
"""

from __future__ import annotations

import os
from pathlib import Path

# PyTorch and other libraries each ship their own copy of a math library (OpenMP).
# Without this line, loading both stops the program on Windows and macOS.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from embed_inpainted_scenes import embed_inpainted_scenes
from instapose_zip_dataset import instapose_zip_loader
from person_mask_mask2former import Mask2FormerPersonMasker
from pose_extraction import PoseExtractor
from pose_library import save_pose_library
from scene_embeddings_vitl16 import EMBEDDING_DIM, VitL16SceneEmbedder
from scene_index import build_scene_index
from telea_inpainting import TeleaInpainter

# The InstaPose paper uses Mask2Former with the Swin-Large backbone.
MASK_MODEL = "facebook/mask2former-swin-large-coco-instance"
# 64 suits an 80 GB GPU (A100). Lower to 32, 16 or less on smaller GPUs
BATCH_SIZE = 64

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "library"
EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npz"
INDEX_DIR = OUTPUT_DIR / "index"
POSES_PATH = OUTPUT_DIR / "poses.npz"


def _filled_batches(loader, masker, inpainter, extractor, poses):
    """
    Find the poses, then mask and inpaint each batch as it streams in.

    Args:
        loader (DataLoader): Batches from instapose_zip_loader.
        masker (Mask2FormerPersonMasker): Makes the person masks.
        inpainter (TeleaInpainter): Fills in the masked person.
        extractor (PoseExtractor): Finds the pose in each original photo.
        poses (list): Gets one (name, part, pose) added for each photo with a pose.

    Yields:
        dict: One inpainted batch at a time, with image, name, and part.
    """
    seen = 0
    for batch in loader:
        # MediaPipe works on the original photos on the CPU while the GPU masks them
        job = extractor.start(batch["image"])
        filled = inpainter(batch, masker(batch["image"]))
        for name, part, pose in zip(batch["name"], batch["part"], extractor.finish(job)):
            if pose is not None:
                poses.append((name, part, pose))
        seen += len(filled["image"])
        shard = filled["part"][-1] if filled["part"] else ""
        print(f"inpainted {seen} scenes through {shard}", flush=True)
        yield filled


def main() -> None:
    """Build the scene library, its FAISS index, and the pose library."""
    print("Loading MediaPipe, Mask2Former, and ViT-L/16.")
    extractor = PoseExtractor()
    masker = Mask2FormerPersonMasker(model_name=MASK_MODEL)
    inpainter = TeleaInpainter()
    embedder = VitL16SceneEmbedder()
    loader = instapose_zip_loader(batch_size=BATCH_SIZE)
    print(f"Streaming batches of {BATCH_SIZE}.")
    poses = []
    embeddings_path = embed_inpainted_scenes(
        _filled_batches(loader, masker, inpainter, extractor, poses),
        EMBEDDINGS_PATH,
        embedder,
        embedding_dim=EMBEDDING_DIM,
    )
    extractor.close()
    print(f"Wrote {embeddings_path}")
    index_dir = build_scene_index(embeddings_path, INDEX_DIR)
    print(f"Wrote {index_dir}")
    poses_path = save_pose_library(POSES_PATH, poses)
    print(f"Wrote {poses_path} ({len(poses)} poses)")


if __name__ == "__main__":
    main()
