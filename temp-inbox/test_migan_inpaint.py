"""Fill person holes with Places2 MI-GAN on 10 InstaPose photos.

One zip shard is chosen from JeffL2019/D2KPoseDataset, then 10 photos are
drawn from that shard. YOLO26 nano marks the people. The Places2 MI-GAN
pipeline fills those holes. Person pixels in the middle panel keep their
color and the rest of that panel is black.

The weights are the official ONNX export of migan_512_places2, file
migan_pipeline_v2.onnx in andraniksargsyan/migan (about 28 MB). The
pipeline resizes each crop to 512 inside the graph. Before that call,
preprocessing flips the person mask: YOLO uses 255 for the person, and
this pipeline uses 255 for pixels to keep and 0 for the hole.

Hugging Face reads HF_TOKEN from the environment. The first run
downloads that shard (about 370 MB), yolo26n-seg.pt, and the MI-GAN
file. One shard is used so a Colab run does not pull every zip.

From the repo root, after pip install onnxruntime ultralytics:

    python temp-inbox/test_migan_inpaint.py
    python temp-inbox/test_migan_inpaint.py 10
"""

from __future__ import annotations

import random
import sys
import time
import zipfile
from pathlib import Path
from typing import TypedDict

_INBOX = Path(__file__).resolve().parent
sys.path.insert(0, str(_INBOX))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download, list_repo_files  # noqa: E402
from PIL import Image  # noqa: E402

from instapose_zip_dataset import (  # noqa: E402
    REPO_ID,
    REPO_TYPE,
    _jpeg_members,
    _read_jpeg,
)
from person_mask_yolo26 import Yolo26PersonMasker  # noqa: E402

# Photos drawn from the one shard chosen for this run.
N = 10
# Draws the same shard and photos again.
SEED = 0
MIGAN_REPO = "andraniksargsyan/migan"
MIGAN_FILE = "migan_pipeline_v2.onnx"
OUTPUT_DIR = _INBOX / "migan_preview"


class _Sample(TypedDict):
    """One photo and the shard it came from."""

    part: str
    name: str
    image: Image.Image


def _sample_count() -> int:
    """Return N, or the positive integer passed on the command line.

    Returns:
        How many photos to fill.

    Raises:
        SystemExit: The command line is not a single positive integer.
    """
    if len(sys.argv) == 1:
        return N
    if len(sys.argv) == 2 and sys.argv[1].isdigit() and int(sys.argv[1]) >= 1:
        return int(sys.argv[1])
    raise SystemExit("Usage: python temp-inbox/test_migan_inpaint.py [N]")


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


def _load_session() -> ort.InferenceSession:
    """Download the Places2 MI-GAN pipeline and open a session.

    CUDA is used when the installed ONNX Runtime provides it. Otherwise
    the session runs on CPU. The file is about 28 MB.

    Returns:
        A session whose inputs are named image and mask.
    """
    print(f"Loading {MIGAN_REPO}/{MIGAN_FILE}.")
    path = hf_hub_download(MIGAN_REPO, MIGAN_FILE)
    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        providers.insert(0, "CUDAExecutionProvider")
    try:
        session = ort.InferenceSession(path, providers=providers)
    except Exception as error:
        if providers == ["CPUExecutionProvider"]:
            raise
        print(f"CUDA provider failed ({error}). Using CPU.")
        session = ort.InferenceSession(
            path, providers=["CPUExecutionProvider"]
        )
    names = [item.name for item in session.get_inputs()]
    print(f"MI-GAN inputs {names}. Provider {session.get_providers()[0]}.")
    return session


def _preprocess(
    image: Image.Image,
    mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pack one photo and flip its person mask for Places2 MI-GAN.

    YOLO marks the person with 255. This pipeline keeps pixels at 255
    and fills pixels at 0, so the mask is flipped before the call.

    Args:
        image: One RGB photo at its JPEG size.
        mask: Person mask for that photo, 255 on the person.

    Returns:
        image and mask tensors shaped (1, 3, H, W) and (1, 1, H, W).
    """
    rgb = np.asarray(image, dtype=np.uint8)
    keep = (255 - mask).astype(np.uint8)
    return {
        "image": np.transpose(rgb, (2, 0, 1))[None],
        "mask": keep[None, None],
    }


def _frame(result: np.ndarray, image: Image.Image) -> Image.Image:
    """Turn the pipeline output into an RGB image at the photo size.

    Args:
        result: The session output, shaped (1, 3, H, W).
        image: The photo that was sent in.

    Returns:
        The filled photo.

    Raises:
        RuntimeError: The output height or width differs from the photo.
    """
    frame = np.transpose(result[0], (1, 2, 0))
    if frame.shape[0] != image.height or frame.shape[1] != image.width:
        raise RuntimeError(
            f"MI-GAN returned {frame.shape[1]}x{frame.shape[0]} "
            f"for a {image.width}x{image.height} photo."
        )
    if frame.dtype != np.uint8:
        frame = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
    return Image.fromarray(frame)


def _fill(
    session: ort.InferenceSession,
    image: Image.Image,
    mask: np.ndarray,
) -> tuple[Image.Image, float]:
    """Flip the person mask, run Places2 MI-GAN, and time the call.

    Args:
        session: Loaded MI-GAN session.
        image: One RGB photo at its JPEG size.
        mask: Person mask for that photo, 255 on the person.

    Returns:
        The filled photo, and the MI-GAN seconds. A photo with no
        person is returned unchanged and the time is zero.
    """
    if not (mask > 0).any():
        return image, 0.0
    started = time.perf_counter()
    result = session.run(None, _preprocess(image, mask))[0]
    seconds = time.perf_counter() - started
    return _frame(result, image), seconds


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
    mask: np.ndarray,
    filled: Image.Image,
) -> list[tuple[str, Image.Image]]:
    """Return the raw frame, the person view, and the MI-GAN fill."""
    return [
        ("Raw", image),
        (
            f"YOLO26\nPerson/all pixels: {_percent(mask):.0f}%",
            _kept(image, mask),
        ),
        ("MI-GAN", filled),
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
    mask: np.ndarray,
    filled: Image.Image,
    seconds: float,
) -> None:
    """Write one three-panel result for a single photo."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.6), layout="constrained")
    _draw(axes, _panels(sample["image"], mask, filled))
    fig.suptitle(
        f"{sample['part']}  {sample['name']}\n"
        f"YOLO26 person mask, Places2 MI-GAN, {seconds:.2f} s",
        fontsize=9,
    )
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def _save_overview(
    path: Path,
    rows: list[tuple[_Sample, np.ndarray, Image.Image]],
) -> None:
    """Write every sample as one row of the same three panels."""
    fig, axes = plt.subplots(
        len(rows),
        3,
        figsize=(9, 3.2 * len(rows)),
        squeeze=False,
        layout="constrained",
    )
    for index, (sample, mask, filled) in enumerate(rows):
        _draw(axes[index], _panels(sample["image"], mask, filled))
        axes[index, 0].set_ylabel(
            sample["name"],
            fontsize=6,
            rotation=0,
            ha="right",
            va="center",
        )
    fig.suptitle("Places2 MI-GAN person removal on YOLO26 masks", fontsize=11)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Sample one shard, remove the people with MI-GAN, and save PNGs."""
    count = _sample_count()
    print(f"Seed {SEED}.")
    samples = _sample_photos(random.Random(SEED), count)
    print("Loading YOLO26 nano.")
    masker = Yolo26PersonMasker()
    session = _load_session()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[_Sample, np.ndarray, Image.Image]] = []
    elapsed: list[float] = []
    for index, sample in enumerate(samples, start=1):
        image = sample["image"]
        mask = masker([image])[0]
        filled, seconds = _fill(session, image, mask)
        path = OUTPUT_DIR / f"sample_{index:02d}.png"
        _save_sample(path, sample, mask, filled, seconds)
        rows.append((sample, mask, filled))
        elapsed.append(seconds)
        print(
            f"{index}/{count} {sample['part']} {sample['name']} "
            f"person {_percent(mask):.0f}%  MI-GAN {seconds:.2f}s "
            f"-> {path.name}"
        )
        del image, mask, filled
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    overview = OUTPUT_DIR / "overview.png"
    _save_overview(overview, rows)
    filled_times = [seconds for seconds in elapsed if seconds > 0]
    if filled_times:
        mean = sum(filled_times) / len(filled_times)
        print(f"Mean MI-GAN time {mean:.2f}s over {len(filled_times)} photos.")
    print(f"Wrote {overview}")


if __name__ == "__main__":
    main()
