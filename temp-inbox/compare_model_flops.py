"""Count forward GFLOPs for one median-sized InstaPose photo.

A sample of 100 JPEG headers from the local InstaPose folders gives the
median photo. That photo is the middle image when the sample is ordered
by pixel count. The draw uses a fixed seed, and only those 100 files are
opened. Each model then receives a blank photo of that size. The count
uses the tensor that model's own preprocessing produces, so Mask2Former
is counted after its processor and YOLO26 after letterboxing.

PyTorch's FlopCounterMode counts one eval forward. A multiply and an add
are two operations. The resize, mask post-processing, and YOLO's
non-maximum suppression sit outside that forward.

Set DSCI535_DATASETS to the folder that holds the part directories. From
the repo root:

    python temp-inbox/compare_model_flops.py
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

# Anaconda MKL and PyTorch both ship libiomp5md.dll. Without this,
# the second load aborts the process on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_INBOX = Path(__file__).resolve().parent
sys.path.insert(0, str(_INBOX))

# Markers that store the frame height and width.
_SOF = {
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
}
_LOCAL_ROOT = Path(
    r"C:\Users\jesse_ccn\Documents\Rice University\DSCI 535\Datasets"
)
INSTAPOSE_MODEL = "facebook/mask2former-swin-large-coco-instance"
MOBILE_MODEL = "yolo26n-seg.pt"
YOLO_IMAGE_SIZE = 640
SAMPLE_SIZE = 100
SEED = 0


def _dataset_root() -> Path:
    """Return the folder that holds the unpacked InstaPose part directories.

    Returns:
        Directory containing instapose_img_247k_part_01 and its siblings.

    Raises:
        SystemExit: Neither the environment path nor the local path has
            those part directories.
    """
    chosen = os.environ.get("DSCI535_DATASETS")
    root = Path(chosen) if chosen else _LOCAL_ROOT
    parts = list(root.glob("instapose_img_247k_part_*"))
    if not any(part.is_dir() for part in parts):
        raise SystemExit(f"No InstaPose part folders in {root}.")
    return root


def _jpeg_size(path: Path) -> tuple[int, int]:
    """Return one JPEG's width and height from its header.

    Args:
        path: Path of one JPEG file.

    Returns:
        Width and height in pixels.

    Raises:
        ValueError: The file is not a JPEG or has no size marker.
    """
    with path.open("rb") as handle:
        if handle.read(2) != b"\xff\xd8":
            raise ValueError(f"{path} is not a JPEG.")
        while True:
            marker = handle.read(1)
            if not marker:
                raise ValueError(f"{path} has no size marker.")
            if marker != b"\xff":
                continue
            code = handle.read(1)
            while code == b"\xff":
                code = handle.read(1)
            if not code:
                raise ValueError(f"{path} has no size marker.")
            value = code[0]
            if value in (0x01, 0xD8, 0xD9) or 0xD0 <= value <= 0xD7:
                continue
            length_bytes = handle.read(2)
            if len(length_bytes) < 2:
                raise ValueError(f"{path} has a truncated marker.")
            length = int.from_bytes(length_bytes, "big")
            if value in _SOF:
                body = handle.read(5)
                if len(body) < 5:
                    raise ValueError(f"{path} has a truncated size marker.")
                height = int.from_bytes(body[1:3], "big")
                width = int.from_bytes(body[3:5], "big")
                return width, height
            handle.seek(length - 2, os.SEEK_CUR)


def _is_jpeg(name: str) -> bool:
    """Return whether a file name is a JPEG.

    Args:
        name: File name, not a full path.

    Returns:
        True when the suffix is .jpg or .jpeg.
    """
    lowered = name.lower()
    return lowered.endswith(".jpg") or lowered.endswith(".jpeg")


def _sample_sizes(
    root: Path,
    sample_size: int = SAMPLE_SIZE,
    seed: int = SEED,
) -> list[tuple[int, int]]:
    """Read width and height for a random sample of JPEGs.

    The draw is uniform across every part folder. Directory entries are
    visited so the sample can be chosen, and only the chosen files are
    opened.

    Args:
        root: Folder that holds the part directories.
        sample_size: How many photos to open.
        seed: Seed for the draw. The same seed selects the same files
            when the folders are unchanged.

    Returns:
        One (width, height) pair per sampled JPEG.

    Raises:
        RuntimeError: The folders contain fewer JPEGs than sample_size.
    """
    rng = random.Random(seed)
    chosen: list[Path] = []
    seen = 0
    parts = sorted(
        part for part in root.glob("instapose_img_247k_part_*") if part.is_dir()
    )
    for part in parts:
        for entry in os.scandir(part):
            if not entry.is_file() or not _is_jpeg(entry.name):
                continue
            seen += 1
            if len(chosen) < sample_size:
                chosen.append(Path(entry.path))
                continue
            index = rng.randrange(seen)
            if index < sample_size:
                chosen[index] = Path(entry.path)
    if seen < sample_size:
        raise RuntimeError(
            f"{root} has {seen} JPEGs, fewer than the sample of {sample_size}."
        )
    return [_jpeg_size(path) for path in chosen]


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
    sizes = _sample_sizes(_dataset_root())
    width, height = _median_size(sizes)
    matches = sum(size == (width, height) for size in sizes)
    print(
        f"Sample of {len(sizes)} photos, seed {SEED}. "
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
