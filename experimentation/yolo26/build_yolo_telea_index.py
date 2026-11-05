"""Build a YOLO and Telea scene index from the streamed InstaPose photos.

One batch is masked, filled, and embedded before the next batch is
pulled from the loader. The person masker is YOLO26 segmentation. The
fill is Telea. The embedder is the YOLO26 classifier. The matrix is
written when the stream ends, and the FAISS index is built from that
file.

Hugging Face reads HF_TOKEN from the environment. The first run
downloads the two YOLO26 nano checkpoints.

From the repo root:

    python experimentation/yolo26/build_yolo_telea_index.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Anaconda MKL and PyTorch both ship libiomp5md.dll. Without this,
# the second load aborts the process on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from embed_inpainted_scenes import embed_inpainted_scenes  # noqa: E402
from telea_inpainting import TeleaInpainter  # noqa: E402
from instapose_zip_dataset import instapose_zip_loader  # noqa: E402
from person_mask_yolo26 import Yolo26PersonMasker  # noqa: E402
from scene_embeddings_yolo26 import Yolo26SceneEmbedder  # noqa: E402
from scene_index import build_scene_index  # noqa: E402

# Nano segmentation and classification saturate well below an A100.
# Telea fills the photos in one batch across CPU cores.
BATCH_SIZE = 64
OUTPUT_DIR = ROOT / "data" / "library_yolo26"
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
    print("Loading the YOLO26 masker and the YOLO26 scene embedder.")
    masker = Yolo26PersonMasker()
    inpainter = TeleaInpainter()
    embedder = Yolo26SceneEmbedder()
    loader = instapose_zip_loader(batch_size=BATCH_SIZE)
    print(f"Streaming batches of {BATCH_SIZE}.")
    embeddings_path = embed_inpainted_scenes(
        _filled_batches(loader, masker, inpainter),
        EMBEDDINGS_PATH,
        embedder,
        embedding_dim=embedder.embedding_dim,
    )
    print(f"Wrote {embeddings_path}")
    index_dir = build_scene_index(embeddings_path, INDEX_DIR)
    print(f"Wrote {index_dir}")


if __name__ == "__main__":
    main()
