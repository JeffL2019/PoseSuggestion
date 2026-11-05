"""
Builds the scene library: every InstaPose photo is masked, inpainted, encoded, and indexed.

Steps, following the InstaPose paper (except the smaller Mask2Former, see MASK_MODEL):
    1. Mask the person with Mask2Former (Swin-Tiny)
    2. Fill in the person with Telea
    3. Encode the background with ViT-L/16
    4. Save all vectors and build a FAISS index

Photos are processed one batch at a time while they stream from Hugging Face.
The first run downloads the Mask2Former and ViT-L/16 weights.

Usage (from the repository root):
    python src/build_library.py

Results:
    data/library/embeddings.npz    One vector per photo, with its name and zip file
    data/library/index/            The FAISS index and photo names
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
from scene_embeddings_vitl16 import EMBEDDING_DIM, VitL16SceneEmbedder
from scene_index import build_scene_index
from telea_inpainting import TeleaInpainter

# The paper uses Swin-Large. Swin-Tiny does about a quarter of the work, which cuts the
# full build from roughly 13 hours to 4-7 hours on one GPU. Every photo has one large,
# fully visible person, so the smaller model's masks should be close.
MASK_MODEL = "facebook/mask2former-swin-tiny-coco-instance"
# Lower this if the GPU runs out of memory
BATCH_SIZE = 16

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "library"
EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npz"
INDEX_DIR = OUTPUT_DIR / "index"


def _filled_batches(loader, masker, inpainter):
    """
    Mask and inpaint each batch as it streams in.

    Args:
        loader (DataLoader): Batches from instapose_zip_loader.
        masker (Mask2FormerPersonMasker): Makes the person masks.
        inpainter (TeleaInpainter): Fills in the masked person.

    Yields:
        dict: One inpainted batch at a time, with image, name, and part.
    """
    seen = 0
    for batch in loader:
        filled = inpainter(batch, masker(batch["image"]))
        seen += len(filled["image"])
        shard = filled["part"][-1] if filled["part"] else ""
        print(f"inpainted {seen} scenes through {shard}", flush=True)
        yield filled


def main() -> None:
    """Build the scene library and its FAISS index."""
    print("Loading Mask2Former and ViT-L/16.")
    masker = Mask2FormerPersonMasker(model_name=MASK_MODEL)
    inpainter = TeleaInpainter()
    embedder = VitL16SceneEmbedder()
    loader = instapose_zip_loader(batch_size=BATCH_SIZE)
    print(f"Streaming batches of {BATCH_SIZE}.")
    embeddings_path = embed_inpainted_scenes(
        _filled_batches(loader, masker, inpainter),
        EMBEDDINGS_PATH,
        embedder,
        embedding_dim=EMBEDDING_DIM,
    )
    print(f"Wrote {embeddings_path}")
    index_dir = build_scene_index(embeddings_path, INDEX_DIR)
    print(f"Wrote {index_dir}")


if __name__ == "__main__":
    main()
