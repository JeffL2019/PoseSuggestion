"""Save one embeddings matrix from a stream of inpainted scenes.

The input is the batch dict inpainting returns: image, name, and part.
Any scene embedder can supply the rows. The file is written once, after
the stream ends.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from instapose_zip_dataset import InstaPoseBatch


def embed_inpainted_scenes(
    batches: Iterable[InstaPoseBatch],
    output_path: str | Path,
    embedder: Callable[[list[Image.Image]], torch.Tensor],
    embedding_dim: int,
) -> Path:
    """Embed each inpainted scene and save the matrix when the stream ends.

    Args:
        batches: Inpainting steps. Each item has image, name, and part
            lists of equal length. Photos stay at their JPEG size.
            instapose_zip_loader yields this same dict.
        output_path: npz path written after the iterator is exhausted.
            Parent folders are created.
        embedder: Maps one batch of RGB photos to a float tensor with
            one row per photo.
        embedding_dim: Width written when the stream is empty. A stream
            that yields photos uses the width the embedder returns.

    Returns:
        The path of the written npz. embeddings is float32 with one row
        per photo. name and part follow that order. Row i is the
        embedding of the i-th filename from the i-th shard.
    """
    rows: list[torch.Tensor] = []
    names: list[str] = []
    parts: list[str] = []
    for batch in batches:
        images = batch["image"]
        if not images:
            continue
        embedded = embedder(images).detach().to(
            dtype=torch.float32, device="cpu"
        )
        rows.append(embedded)
        names.extend(batch["name"])
        parts.extend(batch["part"])
    if rows:
        matrix = torch.cat(rows, dim=0).numpy()
    else:
        matrix = np.zeros((0, embedding_dim), dtype=np.float32)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        embeddings=matrix,
        name=np.asarray(names, dtype=np.str_),
        part=np.asarray(parts, dtype=np.str_),
    )
    return path
