"""Save one embeddings matrix from a stream of inpainted scenes.

The input is the batch dict inpainting returns: image, name, and part.
Any scene embedder can supply the rows. The file is written once, after
the stream ends.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from instapose_zip_dataset import InstaPoseBatch

SceneEmbedder = Callable[[list[Image.Image]], torch.Tensor]


def _batch_fields(
    batch: Mapping[str, Any],
) -> tuple[list[Image.Image], list[str], list[str]]:
    """Return image, name, and part when they align.

    Args:
        batch: One inpainting step.

    Returns:
        The three fields, in that order.

    Raises:
        ValueError: A field is missing, or the three sequences differ in
            length. Raised before any embedding call.
    """
    missing = [
        field for field in ("image", "name", "part") if field not in batch
    ]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            "An inpainted batch must contain image, name, and part. "
            f"Missing {joined}."
        )
    images = batch["image"]
    names = batch["name"]
    parts = batch["part"]
    if len(images) != len(names) or len(images) != len(parts):
        raise ValueError(
            "image, name, and part must be the same length. "
            f"Got {len(images)}, {len(names)}, and {len(parts)}."
        )
    return images, names, parts


def _rows(
    embedded: torch.Tensor, count: int, embedding_dim: int
) -> torch.Tensor:
    """Return a CPU float32 matrix with one row per photo.

    Args:
        embedded: Embedder output for one batch.
        count: Photos in that batch.
        embedding_dim: Length of each row.

    Returns:
        A detached CPU tensor of shape (count, embedding_dim).

    Raises:
        ValueError: The embedder output is not that tensor.
    """
    if not isinstance(embedded, torch.Tensor):
        raise ValueError(
            "The embedder must return a float tensor. "
            f"Got {type(embedded).__name__}."
        )
    if embedded.shape != (count, embedding_dim):
        raise ValueError(
            f"The embedder must return one {embedding_dim}-d row per photo. "
            f"Got shape {tuple(embedded.shape)} for {count} photos."
        )
    return embedded.detach().to(dtype=torch.float32, device="cpu")


def embed_inpainted_scenes(
    batches: Iterable[InstaPoseBatch],
    output_path: str | Path,
    embedder: SceneEmbedder,
    embedding_dim: int = 1024,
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
        embedding_dim: Length of each embedding. Defaults to 1024, the
            ViT-L/16 class token.

    Returns:
        The path of the written npz. embeddings is float32 of shape
        (N, embedding_dim). name and part each have length N. Row i is
        the embedding of the i-th filename from the i-th shard.

    Raises:
        ValueError: A batch is missing image, name, or part, the three
            lists differ in length, or an embedding matrix does not have
            one row of embedding_dim per photo. Nothing is written.
    """
    rows: list[torch.Tensor] = []
    names: list[str] = []
    parts: list[str] = []
    for batch in batches:
        images, batch_names, batch_parts = _batch_fields(batch)
        if not images:
            continue
        embedded = _rows(embedder(images), len(images), embedding_dim)
        rows.append(embedded)
        names.extend(batch_names)
        parts.extend(batch_parts)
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
