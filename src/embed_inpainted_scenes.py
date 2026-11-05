"""
Runs a scene encoder over a stream of background photos and saves all the vectors to one file.

Works with any encoder that turns a list of photos into a tensor with one row per photo.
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
    """
    Encode every photo in the stream and save the results as one .npz file.

    Args:
        batches (Iterable[InstaPoseBatch]): Batches of background photos with image, name, and part lists.
        output_path (str | Path): Where to save the .npz file. Folders are created if needed.
        embedder (Callable): Turns a list of photos into a tensor with one row per photo.
        embedding_dim (int): Vector length, used only if the stream has no photos.

    Returns:
        Path: The saved file. It holds embeddings (one row per photo), name, and part,
            all in the same order.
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
    # Written once at the end, after every batch has been encoded
    np.savez(
        path,
        embeddings=matrix,
        name=np.asarray(names, dtype=np.str_),
        part=np.asarray(parts, dtype=np.str_),
    )
    return path
