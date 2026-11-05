"""Count forward GFLOPs for one median-sized InstaPose photo.

One zip shard is chosen from JeffL2019/D2KPoseDataset, then 100 JPEG
headers are drawn from that shard. The median photo is the middle image
when that sample is ordered by pixel count. The draw uses a fixed seed.
Each model then receives a blank photo of that size. The count uses the
tensor that model's own preprocessing produces, so Mask2Former is counted
after its processor and YOLO26 after letterboxing.

PyTorch's FlopCounterMode counts one eval forward. A multiply and an add
are two operations. The resize, mask post-processing, and YOLO's
non-maximum suppression sit outside that forward.

Hugging Face reads HF_TOKEN from the environment. The first run downloads
that shard (about 370 MB), the Swin-Large weights, and yolo26n-seg.pt.
One shard is used so a Colab run does not pull every zip.

From the repo root:

    python evaluation/mask_comparison/compare_model_flops.py
"""

from __future__ import annotations

import random
import sys
import zipfile
from pathlib import Path
from typing import BinaryIO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experimentation" / "yolo26"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download, list_repo_files  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from instapose_zip_dataset import (  # noqa: E402
    REPO_ID,
    REPO_TYPE,
    _jpeg_members,
)

# Markers that store the frame height and width.
_SOF = {
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
}
INSTAPOSE_MODEL = "facebook/mask2former-swin-large-coco-instance"
MOBILE_MODEL = "yolo26n-seg.pt"
YOLO_IMAGE_SIZE = 640
SAMPLE_SIZE = 100
SEED = 0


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


def _discard(handle: BinaryIO, count: int) -> bool:
    """Read and drop bytes. Return whether the stream held all of them.

    Args:
        handle: Open byte stream.
        count: How many bytes to drop.

    Returns:
        False when the stream ends before count bytes have been read.
    """
    remaining = count
    while remaining > 0:
        chunk = handle.read(min(remaining, 1 << 16))
        if not chunk:
            return False
        remaining -= len(chunk)
    return True


def _jpeg_size(handle: BinaryIO, label: str) -> tuple[int, int]:
    """Return one JPEG's width and height from its header.

    Args:
        handle: Open JPEG bytes, positioned at the start.
        label: Name used in error messages.

    Returns:
        Width and height in pixels.

    Raises:
        ValueError: The bytes are not a JPEG or have no size marker.
    """
    if handle.read(2) != b"\xff\xd8":
        raise ValueError(f"{label} is not a JPEG.")
    while True:
        marker = handle.read(1)
        if not marker:
            raise ValueError(f"{label} has no size marker.")
        if marker != b"\xff":
            continue
        code = handle.read(1)
        while code == b"\xff":
            code = handle.read(1)
        if not code:
            raise ValueError(f"{label} has no size marker.")
        value = code[0]
        if value in (0x01, 0xD8, 0xD9) or 0xD0 <= value <= 0xD7:
            continue
        length_bytes = handle.read(2)
        if len(length_bytes) < 2:
            raise ValueError(f"{label} has a truncated marker.")
        length = int.from_bytes(length_bytes, "big")
        if value in _SOF:
            body = handle.read(5)
            if len(body) < 5:
                raise ValueError(f"{label} has a truncated size marker.")
            height = int.from_bytes(body[1:3], "big")
            width = int.from_bytes(body[3:5], "big")
            return width, height
        if length < 2 or not _discard(handle, length - 2):
            raise ValueError(f"{label} has a truncated marker.")


def _sample_sizes(
    sample_size: int = SAMPLE_SIZE,
    seed: int = SEED,
) -> tuple[str, list[tuple[int, int]]]:
    """Download one shard and read a random sample of JPEG headers.

    Args:
        sample_size: How many photos to open.
        seed: Seed for the shard and the photo choice. The same seed
            selects the same shard and files while the dataset is unchanged.

    Returns:
        The shard stem, and one (width, height) pair per sampled JPEG.

    Raises:
        RuntimeError: The chosen shard has fewer JPEGs than sample_size.
    """
    rng = random.Random(seed)
    shard = rng.choice(_zip_shards())
    print(f"Downloading {shard}.")
    downloaded = hf_hub_download(REPO_ID, shard, repo_type=REPO_TYPE)
    part = Path(shard).stem
    with zipfile.ZipFile(downloaded) as archive:
        members = _jpeg_members(archive)
        if len(members) < sample_size:
            raise RuntimeError(
                f"{shard} has {len(members)} JPEGs, fewer than {sample_size}."
            )
        chosen = rng.sample(members, sample_size)
        sizes = []
        for member in chosen:
            with archive.open(member) as raw:
                sizes.append(_jpeg_size(raw, member))
    return part, sizes


def _median_size(sizes: list[tuple[int, int]]) -> tuple[int, int]:
    """Return the size of the middle photo by pixel count.

    Args:
        sizes: Width and height of the sampled photos.

    Returns:
        Width and height of the median photo.
    """
    ordered = sorted(sizes, key=lambda size: (size[0] * size[1], size[1], size[0]))
    return ordered[len(ordered) // 2]


def _gflops(module: torch.nn.Module, args: tuple, kwargs: dict) -> float:
    """Count one eval forward and return the total in GFLOPs.

    Args:
        module: Network to run.
        args: Positional inputs.
        kwargs: Keyword inputs.

    Returns:
        Billions of floating-point operations in that forward.
    """
    module.eval()
    with torch.no_grad():
        with FlopCounterMode(display=False) as counter:
            module(*args, **kwargs)
    return counter.get_total_flops() / 1e9


def _count_mask2former(width: int, height: int) -> tuple[tuple[int, int], float]:
    """Count Mask2Former on the tensor its processor builds.

    Args:
        width: Median photo width.
        height: Median photo height.

    Returns:
        Network input as (width, height), and the forward GFLOPs.
    """
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(INSTAPOSE_MODEL)
    model = (
        Mask2FormerForUniversalSegmentation
        .from_pretrained(INSTAPOSE_MODEL)
        .to(device)
        .eval()
    )
    image = Image.new("RGB", (width, height))
    encoded = processor(images=image, return_tensors="pt")
    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in encoded.items()
    }
    pixels = inputs["pixel_values"]
    network_size = (int(pixels.shape[-1]), int(pixels.shape[-2]))
    return network_size, _gflops(model, (), inputs)


def _count_yolo(width: int, height: int) -> tuple[tuple[int, int], float]:
    """Count YOLO26 on the tensor letterboxing produces.

    Args:
        width: Median photo width.
        height: Median photo height.

    Returns:
        Network input as (width, height), and the forward GFLOPs.
    """
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox

    device = "cuda" if torch.cuda.is_available() else "cpu"
    yolo = YOLO(MOBILE_MODEL)
    network = yolo.model.to(device).eval()
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    boxed = LetterBox(new_shape=YOLO_IMAGE_SIZE)(image=blank)
    tensor = torch.from_numpy(boxed).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device=device, dtype=torch.float32)
    network_size = (int(tensor.shape[-1]), int(tensor.shape[-2]))
    return network_size, _gflops(network, (tensor,), {})


def main() -> None:
    """Print the median photo size and one forward GFLOP count per model."""
    part, sizes = _sample_sizes()
    width, height = _median_size(sizes)
    matches = sum(size == (width, height) for size in sizes)
    print(
        f"Sample of {len(sizes)} photos from {part}, seed {SEED}. "
        f"Median is {width}x{height}. "
        f"{matches} photos in the sample have that size."
    )
    print("Counting Mask2Former Swin-Large.")
    mask_size, mask_gflops = _count_mask2former(width, height)
    print(
        f"Mask2Former network input {mask_size[0]}x{mask_size[1]}: "
        f"{mask_gflops:.2f} GFLOPs."
    )
    print("Counting YOLO26 nano.")
    yolo_size, yolo_gflops = _count_yolo(width, height)
    print(
        f"YOLO26 nano network input {yolo_size[0]}x{yolo_size[1]}: "
        f"{yolo_gflops:.2f} GFLOPs."
    )


if __name__ == "__main__":
    main()
