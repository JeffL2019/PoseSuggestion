"""Save ViT-L/16 embeddings for a short prefix of the InstaPose stream.

Uses :func:`instapose_zip_dataset.instapose_zip_loader` and
:func:`scene_embeddings.embed_inpainted_scenes`. The run keeps a few
batches and then stops. The loader still downloads the first zip shard
before the first batch. The photos are the streamed JPEGs, and the batch
dict is the one the embedding function reads. The Hub client reads
``HF_TOKEN`` from the environment when it is set.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path

import numpy as np

# temp-inbox is a holding folder, not a package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from instapose_zip_dataset import InstaPoseBatch, instapose_zip_loader  # noqa: E402
from scene_embeddings import VitL16SceneEmbedder, embed_inpainted_scenes  # noqa: E402

BATCH_SIZE = 8
BATCH_LIMIT = 2
OUTPUT_PATH = (
    Path(__file__).resolve().parent / "scene_embedding_smoke" / "embeddings.npz"
)


def first_batches(
    batches: Iterable[InstaPoseBatch], limit: int
) -> Iterator[InstaPoseBatch]:
    """Yield at most ``limit`` batches from ``batches``.

    Args:
        batches: An inpainting-style stream. The InstaPose loader yields
            this same dict.
        limit: How many batches to keep. Must be an integer of at least 1.

    Yields:
        The prefix of ``batches``.

    Raises:
        ValueError: ``limit`` is not an integer of at least 1.
    """
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(f"limit must be an int. Got {limit!r}.")
    if limit < 1:
        raise ValueError(f"limit must be at least 1. Got {limit}.")
    yield from islice(batches, limit)


def main() -> None:
    """Stream a few batches, embed them, and print the saved matrix."""
    loader = instapose_zip_loader(batch_size=BATCH_SIZE)
    embedder = VitL16SceneEmbedder()
    written = embed_inpainted_scenes(
        first_batches(loader, BATCH_LIMIT),
        OUTPUT_PATH,
        embedder,
    )
    saved = np.load(written)
    print(f"Wrote {written}")
    print(
        f"embeddings {tuple(saved['embeddings'].shape)} "
        f"{saved['embeddings'].dtype}"
    )
    print(f"device {embedder.device}")
    for name, part in zip(saved["name"].tolist(), saved["part"].tolist()):
        print(f"{part} {name}")


if __name__ == "__main__":
    main()
