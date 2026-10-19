"""Run one InstaPose batch through mask, inpaint, embed, and index lookup.

The loader still downloads the first zip shard before the first batch.
The Hub client reads ``HF_TOKEN`` from the environment when it is set.
Set ``INPAINTER`` to ``telea`` or ``diffusion`` before running. From the
repo root:

    python temp-inbox/check_retrieval_batch.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "temp-inbox"))
sys.path.insert(0, str(_ROOT / "Diffusion"))
sys.path.insert(0, str(_ROOT / "Telea_Inpainting"))

from instapose_zip_dataset import instapose_zip_loader  # noqa: E402
from person_mask_mask2former import Mask2FormerPersonMasker  # noqa: E402
from scene_embeddings import VitL16SceneEmbedder, embed_inpainted_scenes  # noqa: E402
from scene_index import build_scene_index, lookup_scenes  # noqa: E402

# "telea" or "diffusion".
INPAINTER = "telea"
# Used only when INPAINTER is diffusion.
DIFFUSION_PROMPT = "a photograph of the same place with no people"
BATCH_SIZE = 4
QUERY_INDEX = 0
_OUTPUT = Path(__file__).resolve().parent / "retrieval_check"
FIGURE_PATH = _OUTPUT / "steps.png"
EMBEDDINGS_PATH = _OUTPUT / "embeddings.npz"
INDEX_DIR = _OUTPUT / "index"


def _one_batch() -> dict[str, list]:
    """Return the first loader batch with ``image``, ``name``, and ``part``.

    Returns:
        One InstaPose batch dict.
    """
    loader = instapose_zip_loader(batch_size=BATCH_SIZE)
    batch = next(iter(loader))
    return {
        "image": list(batch["image"]),
        "name": list(batch["name"]),
        "part": list(batch["part"]),
    }


def _inpaint_telea(
    batch: dict[str, list], masks: list[np.ndarray]
) -> dict[str, list]:
    """Fill each person hole with Telea and keep the batch fields.

    Args:
        batch: Raw InstaPose batch.
        masks: One uint8 mask per photo. 255 is the person.

    Returns:
        The same ``name`` and ``part`` lists, with inpainted RGB photos.
    """
    import cv2
    from inpainting import telea_inpaint

    filled: list[Image.Image] = []
    for image, mask in zip(batch["image"], masks, strict=True):
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        repaired = telea_inpaint(bgr, np.asarray(mask))
        rgb = cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB)
        filled.append(Image.fromarray(rgb))
    return {
        "image": filled,
        "name": list(batch["name"]),
        "part": list(batch["part"]),
    }


def _inpaint_diffusion(
    batch: dict[str, list], masks: list[np.ndarray]
) -> dict[str, list]:
    """Fill each person hole with diffusion and keep the batch fields.

    Args:
        batch: Raw InstaPose batch.
        masks: One uint8 mask per photo. 255 is the person.

    Returns:
        The batch dict returned by :class:`DiffusionInpainter`.
    """
    from diffusion_inpainting import DiffusionInpainter

    return DiffusionInpainter()(batch, masks, DIFFUSION_PROMPT)


def _inpaint(batch: dict[str, list], masks: list[np.ndarray]) -> dict[str, list]:
    """Inpaint with the method named by :data:`INPAINTER`.

    Args:
        batch: Raw InstaPose batch.
        masks: One uint8 mask per photo.

    Returns:
        An inpainted batch dict.

    Raises:
        ValueError: :data:`INPAINTER` is not ``telea`` or ``diffusion``.
    """
    if INPAINTER == "telea":
        return _inpaint_telea(batch, masks)
    if INPAINTER == "diffusion":
        return _inpaint_diffusion(batch, masks)
    raise ValueError(
        f'INPAINTER must be "telea" or "diffusion". Got {INPAINTER!r}.'
    )


def _hole_view(image: Image.Image, mask: np.ndarray) -> np.ndarray:
    """Return the photo with the person pixels set to black.

    Args:
        image: One raw RGB photo.
        mask: Its person mask. Nonzero pixels are the hole.

    Returns:
        An RGB array of the photo's size.
    """
    rgb = np.array(image.convert("RGB"))
    rgb[np.asarray(mask) > 0] = 0
    return rgb


def _save_figure(
    batch: dict[str, list],
    masks: list[np.ndarray],
    inpainted: dict[str, list],
    output_path: Path,
) -> None:
    """Save raw, masked, and inpainted rows in one figure.

    Args:
        batch: The raw loader batch.
        masks: Person masks aligned with ``batch``.
        inpainted: The inpainted batch.
        output_path: PNG path. Parent folders are created.
    """
    columns = len(batch["image"])
    figure, axes = plt.subplots(
        3, columns, figsize=(3 * columns, 9), squeeze=False
    )
    rows = (
        ("Raw", [np.asarray(image) for image in batch["image"]]),
        ("Mask", [
            _hole_view(image, mask)
            for image, mask in zip(batch["image"], masks, strict=True)
        ]),
        ("Inpainted", [np.asarray(image) for image in inpainted["image"]]),
    )
    for row, (label, frames) in enumerate(rows):
        for column, frame in enumerate(frames):
            axis = axes[row, column]
            axis.imshow(frame)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(batch["name"][column], fontsize=8)
            if column == 0:
                axis.set_ylabel(label)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _confirm_nearest(inpainted: dict[str, list], embedder: VitL16SceneEmbedder) -> None:
    """Embed one indexed photo again and require it to be the 1-NN.

    Args:
        inpainted: The batch whose rows were written into the index.
        embedder: The same ViT-L/16 used to build those rows.

    Raises:
        RuntimeError: The nearest name or part is a different photo.
    """
    query = embedder([inpainted["image"][QUERY_INDEX]])
    hit = lookup_scenes(INDEX_DIR, query, k=1)[0][0]
    name = inpainted["name"][QUERY_INDEX]
    part = inpainted["part"][QUERY_INDEX]
    print(f"1-NN {hit['part']} {hit['name']} score {hit['score']:.4f}")
    if hit["name"] != name or hit["part"] != part:
        raise RuntimeError(
            f"1-NN was {hit['part']} {hit['name']}. Expected {part} {name}."
        )


def main() -> None:
    """Mask, inpaint, embed, and check one streamed batch."""
    batch = _one_batch()
    print(f"Loaded {len(batch['image'])} photos with {INPAINTER}")
    masks = Mask2FormerPersonMasker()(batch["image"])
    inpainted = _inpaint(batch, masks)
    _save_figure(batch, masks, inpainted, FIGURE_PATH)
    print(f"Wrote {FIGURE_PATH}")
    embedder = VitL16SceneEmbedder()
    embed_inpainted_scenes([inpainted], EMBEDDINGS_PATH, embedder)
    build_scene_index(EMBEDDINGS_PATH, INDEX_DIR)
    _confirm_nearest(inpainted, embedder)


if __name__ == "__main__":
    main()
