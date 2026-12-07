"""
Builds a ViT-L/16 and Telea scene index from the streamed InstaPose photos.

Steps, following the InstaPose paper:
    1. Mask the person with Mask2Former (Swin-Large)
    2. Fill in the person with Telea
    3. Encode the background with ViT-L/16
    4. Save all vectors and build a FAISS index

Photos are processed one batch at a time while they stream from Hugging Face.
The first run downloads the Mask2Former Swin-Large checkpoint and the ViT-L/16
ImageNet weights. Swin-Large and ViT-L/16 both stay loaded. Lower BATCH_SIZE
if the GPU runs out of memory.

Usage (from the repository root):
    python experimentation/scene_only_index/build_vitl16_telea_index.py

Results:
    data/vitl16_telea_index/embeddings.npz    One vector per photo
    data/vitl16_telea_index/index/            The FAISS index and photo names
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# PyTorch and other libraries each ship their own copy of a math library (OpenMP).
# Without this line, loading both stops the program on Windows and macOS.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from embed_inpainted_scenes import embed_inpainted_scenes
from instapose_zip_dataset import instapose_zip_loader
from person_mask_mask2former import Mask2FormerPersonMasker
from scene_embeddings_vitl16 import EMBEDDING_DIM, VitL16SceneEmbedder
from scene_index import build_scene_index
from telea_inpainting import TeleaInpainter

# InstaPose cites Mask2Former at 50.1 AP on COCO instance segmentation.
# That checkpoint is Swin-Large. This script writes the scene index only.
# src/build_library.py also saves a pose for each photo.
MASK_MODEL = "facebook/mask2former-swin-large-coco-instance"
# Swin-Large and ViT-L/16 both stay loaded in fp32. 48 fills a G4 and
# gives Telea one photo per core. Lower this if the GPU runs out of memory.
BATCH_SIZE = 48

OUTPUT_DIR = ROOT / "data" / "vitl16_telea_index"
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
    """Stream the dataset and write the embeddings matrix and the index."""
    print("Loading the Mask2Former masker and the ViT-L/16 scene embedder.")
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
