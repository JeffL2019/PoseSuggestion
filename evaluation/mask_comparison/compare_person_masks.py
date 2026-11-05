"""Compare InstaPose and mobile person masks on random InstaPose photos.

One zip shard is chosen at random from JeffL2019/D2KPoseDataset, then N
photos are drawn from that shard. Each photo is masked with Mask2Former
Swin-Large (the InstaPose checkpoint) and with YOLO26 nano (the mobile
checkpoint). Person pixels keep their color and the rest of the frame is
black. The run writes one PNG per photo plus overview.png under
data/mask_comparison/instapose/.

Hugging Face reads HF_TOKEN from the environment. The first run downloads
that shard (about 370 MB), the Swin-Large weights, and yolo26n-seg.pt.
One shard is used so a Colab run does not pull every zip.

From the repo root:

    python evaluation/mask_comparison/compare_person_masks.py
    python evaluation/mask_comparison/compare_person_masks.py 12
"""

from __future__ import annotations

import os
import random
import sys
import zipfile
from pathlib import Path
from typing import TypedDict

# Anaconda MKL and PyTorch both ship libiomp5md.dll. Without this,
# the second load aborts the process on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experimentation" / "yolo26"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from huggingface_hub import hf_hub_download, list_repo_files  # noqa: E402
from PIL import Image  # noqa: E402

from instapose_zip_dataset import (  # noqa: E402
    REPO_ID,
    REPO_TYPE,
    _jpeg_members,
    _read_jpeg,
)
from person_mask_mask2former import Mask2FormerPersonMasker  # noqa: E402
from person_mask_yolo26 import Yolo26PersonMasker  # noqa: E402

# Photos drawn from the one shard chosen for this run.
N = 8
# Set an int to draw the same shard and photos again.
SEED: int | None = None
# InstaPose cites this checkpoint at 50.1 AP on COCO instance segmentation.
INSTAPOSE_MODEL = "facebook/mask2former-swin-large-coco-instance"
MOBILE_MODEL = "yolo26n-seg.pt"
OUTPUT_DIR = ROOT / "data" / "mask_comparison" / "instapose"


class _Sample(TypedDict):
    """One photo and the shard it came from."""

    part: str
    name: str
    image: Image.Image


def _sample_count() -> int:
    """Return N, or the positive integer passed on the command line.

    Returns:
        How many photos to mask.

    Raises:
        SystemExit: The command line is not a single positive integer.
    """
    if len(sys.argv) == 1:
        return N
    if len(sys.argv) == 2 and sys.argv[1].isdigit() and int(sys.argv[1]) >= 1:
        return int(sys.argv[1])
    raise SystemExit(
        "Usage: python evaluation/mask_comparison/compare_person_masks.py [N]"
    )


def _rng() -> random.Random:
    """Return a generator, printing the seed so a run can be repeated."""
    seed = SEED if SEED is not None else random.SystemRandom().randrange(2**31)
    print(f"Seed {seed}.")
    return random.Random(seed)


def _zip_shards() -> list[str]:
    """Return the dataset zip filenames in sorted order.

    Returns:
        Paths such as instapose_img_247k_part_01.zip.

    Raises:
        RuntimeError: The dataset lists no zip files.
    """
    names = sorted(
        name
        for name in list_repo_files(REPO_ID, repo_type=REPO_TYPE)
        if name.lower().endswith(".zip")
    )
    if not names:
        raise RuntimeError(f"No zip shards in {REPO_ID}.")
    return names


def _sample_photos(rng: random.Random, count: int) -> list[_Sample]:
    """Download one random shard and decode count photos from it.

    Args:
        rng: Generator used for the shard and the photo choice.
        count: How many distinct photos to decode.

    Returns:
        Photos at their JPEG size, in random order.

    Raises:
        RuntimeError: The chosen shard has too few JPEGs.
    """
    shard = rng.choice(_zip_shards())
    print(f"Downloading {shard}.")
    downloaded = hf_hub_download(REPO_ID, shard, repo_type=REPO_TYPE)
    part = Path(shard).stem
    with zipfile.ZipFile(downloaded) as archive:
        members = _jpeg_members(archive)
        if len(members) < count:
            raise RuntimeError(
                f"{shard} has {len(members)} JPEGs, fewer than {count}."
            )
        chosen = rng.sample(members, count)
        return [
            {
                "part": part,
                "name": Path(member).name,
                "image": _read_jpeg(archive, member),
            }
            for member in chosen
        ]


def _kept(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """Keep person pixels and black out the rest of the photo."""
    rgb = np.asarray(image)
    kept = np.zeros_like(rgb)
    kept[mask > 0] = rgb[mask > 0]
    return Image.fromarray(kept)


def _percent(mask: np.ndarray) -> float:
    """Return the percentage of pixels marked as a person."""
    return 100.0 * float((mask > 0).mean())


def _panels(
    image: Image.Image,
    instapose_mask: np.ndarray,
    mobile_mask: np.ndarray,
) -> list[tuple[str, Image.Image]]:
    """Return the raw frame and both person views, with panel titles."""
    return [
        ("Raw", image),
        (
            f"Mask2Former\nPerson/all pixels: {_percent(instapose_mask):.0f}%",
            _kept(image, instapose_mask),
        ),
        (
            f"YOLO26\nPerson/all pixels: {_percent(mobile_mask):.0f}%",
            _kept(image, mobile_mask),
        ),
    ]


def _draw(
    axes: np.ndarray,
    panels: list[tuple[str, Image.Image]],
) -> None:
    """Draw one row of titled panels."""
    for axis, (title, panel) in zip(axes, panels, strict=True):
        axis.imshow(panel)
        axis.set_title(title, fontsize=10)
        axis.axis("off")


def _save_sample(
    path: Path,
    sample: _Sample,
    instapose_mask: np.ndarray,
    mobile_mask: np.ndarray,
) -> None:
    """Write one three-panel comparison for a single photo."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.6), layout="constrained")
    _draw(axes, _panels(sample["image"], instapose_mask, mobile_mask))
    fig.suptitle(
        f"{sample['part']}  {sample['name']}\n"
        "InstaPose Mask2Former Swin-Large vs mobile YOLO26 nano\n",
        fontsize=9,
    )
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def _save_overview(
    path: Path,
    rows: list[tuple[_Sample, np.ndarray, np.ndarray]],
) -> None:
    """Write every sample as one row of the same three panels."""
    fig, axes = plt.subplots(
        len(rows),
        3,
        figsize=(9, 3.2 * len(rows)),
        squeeze=False,
        layout="constrained",
    )
    for index, (sample, instapose_mask, mobile_mask) in enumerate(rows):
        _draw(axes[index], _panels(sample["image"], instapose_mask, mobile_mask))
        axes[index, 0].set_ylabel(
            sample["name"],
            fontsize=6,
            rotation=0,
            ha="right",
            va="center",
        )
    fig.suptitle(
        "InstaPose Mask2Former Swin-Large vs mobile YOLO26 nano",
        fontsize=11,
    )
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Sample one shard, mask each photo with both models, and save PNGs."""
    count = _sample_count()
    samples = _sample_photos(_rng(), count)
    print("Loading Mask2Former Swin-Large and YOLO26 nano.")
    instapose = Mask2FormerPersonMasker(model_name=INSTAPOSE_MODEL)
    mobile = Yolo26PersonMasker(model_name=MOBILE_MODEL)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[_Sample, np.ndarray, np.ndarray]] = []
    for index, sample in enumerate(samples, start=1):
        image = sample["image"]
        instapose_mask = instapose([image])[0]
        mobile_mask = mobile([image])[0]
        path = OUTPUT_DIR / f"sample_{index:02d}.png"
        _save_sample(path, sample, instapose_mask, mobile_mask)
        rows.append((sample, instapose_mask, mobile_mask))
        print(
            f"{index}/{count} {sample['part']} {sample['name']} "
            f"instapose {_percent(instapose_mask):.0f}% "
            f"mobile {_percent(mobile_mask):.0f}% -> {path.name}"
        )
    overview = OUTPUT_DIR / "overview.png"
    _save_overview(overview, rows)
    print(f"Wrote {overview}")


if __name__ == "__main__":
    main()
