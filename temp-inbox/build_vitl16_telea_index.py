"""Build a ViT-L/16 and Telea scene index from the streamed InstaPose photos.

One batch is masked, filled, and embedded before the next batch is
pulled from the loader. The person masker is Mask2Former. The fill is
Telea. The embedder is ViT-L/16. The matrix is written when the stream
ends, and the FAISS index is built from that file.

Hugging Face reads HF_TOKEN from the environment. The first run
downloads the Mask2Former Swin-Large checkpoint and the ViT-L/16
ImageNet-1K weights.

From the repo root:

    python temp-inbox/build_vitl16_telea_index.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Anaconda MKL and PyTorch both ship libiomp5md.dll. Without this,
# the second load aborts the process on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_INBOX = Path(__file__).resolve().parent
sys.path.insert(0, str(_INBOX))
sys.path.insert(0, str(_INBOX.parent / "Telea_Inpainting"))

from embed_inpainted_scenes import embed_inpainted_scenes  # noqa: E402
from inpainting import TeleaInpainter  # noqa: E402
from instapose_zip_dataset import instapose_zip_loader  # noqa: E402
from person_mask_mask2former import Mask2FormerPersonMasker  # noqa: E402
from scene_embeddings_vitl16 import (  # noqa: E402
    EMBEDDING_DIM,
    VitL16SceneEmbedder,
)
from scene_index import build_scene_index  # noqa: E402

# InstaPose cites Mask2Former at 50.1 AP on COCO instance segmentation.
# That checkpoint is Swin-Large.
MASK_MODEL = "facebook/mask2former-swin-large-coco-instance"
# Swin-Large and ViT-L/16 both stay loaded in fp32. Lower this if the
# GPU runs out of memory. Telea fills one batch across CPU cores.
BATCH_SIZE = 16
OUTPUT_DIR = _INBOX / "vitl16_telea_index"
EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npz"
INDEX_DIR = OUTPUT_DIR / "index"


def _filled_batches(loader, masker, inpainter):
    """Yield one Telea-filled batch at a time.

    Args:
        loader: InstaPose batches from instapose_zip_loader.
        masker: Maps a list of RGB photos to person masks.
        inpainter: Fills those masks and returns the same batch dict.

    Yields:
        Inpainted batches with image, name, and part still aligned.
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
