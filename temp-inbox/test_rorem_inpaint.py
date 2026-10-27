"""Fill person holes with RORem on 10 InstaPose photos.

One zip shard is chosen from JeffL2019/D2KPoseDataset, then 10 photos are
drawn from that shard. YOLO26 nano marks the people. RORem fills those
holes at 512 pixels. Person pixels in the middle panel keep their color
and the rest of that panel is black.

The checkpoint is LetsThink/RORem, the mixed-resolution RORem UNet
published for diffusers. The files are already fp16, so the load does
not ask for a separate fp16 variant. That UNet is 2,567,478,084
parameters. The pipeline also loads the two SDXL text encoders and the
VAE, 3,468,852,267 parameters in all, about 6.94 GB on disk. Inference
uses 20 steps. The authors' example uses 50, and they say 15 to 30 also
work. The 4-step LCM checkpoint is a separate download and is not used
here.

Hugging Face reads HF_TOKEN from the environment. The first run
downloads that shard (about 370 MB), yolo26n-seg.pt, and LetsThink/RORem.
One shard is used so a Colab run does not pull every zip. A CUDA GPU is
required.

Colab's torchao is older than this diffusers build. diffusers imports
FqnToConfig, which arrives in torchao 0.15. Upgrade torchao, restart
the runtime, then run the script.

From the repo root, after
pip install -U "torchao>=0.15" diffusers transformers accelerate ultralytics:

    python temp-inbox/test_rorem_inpaint.py
    python temp-inbox/test_rorem_inpaint.py 10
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

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import AutoPipelineForInpainting  # noqa: E402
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
ROREM_ID = "LetsThink/RORem"
# Published diffuser example. The mixed checkpoint is trained at 512
# and at 1024; 512 keeps this test short.
RESOLUTION = 512
# Square dilation, in pixels, applied after the resize to 512.
DILATE = 20
STEPS = 20
GUIDANCE = 1.0
STRENGTH = 0.99
PROMPT = (
    "4K, high quality, masterpiece, Highly detailed, Sharp focus, "
    "Professional, photorealistic, realistic"
)
NEGATIVE_PROMPT = (
    "low quality, worst, bad proportions, blurry, extra finger, "
    "Deformed, disfigured, unclear background"
)
OUTPUT_DIR = _INBOX / "rorem_preview"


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
    raise SystemExit("Usage: python temp-inbox/test_rorem_inpaint.py [N]")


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


def _parameter_count(module: torch.nn.Module) -> int:
    """Return the number of parameters in one pipeline piece."""
    return sum(parameter.numel() for parameter in module.parameters())


def _load_pipe() -> AutoPipelineForInpainting:
    """Load LetsThink/RORem in fp16 and print its parameter counts.

    The repo stores fp16 weights under the default filenames. Asking
    for the fp16 variant looks for files that are not there.

    Returns:
        A pipeline on the CUDA device.
    """
    print(f"Loading {ROREM_ID}.")
    pipe = AutoPipelineForInpainting.from_pretrained(
        ROREM_ID,
        torch_dtype=torch.float16,
    )
    pipe.set_progress_bar_config(disable=True)
    # Decode the 512 result in strips so the VAE peak stays small.
    # Current diffusers removed the pipeline wrapper for this call.
    pipe.vae.enable_slicing()
    pipe.to("cuda")
    unet = _parameter_count(pipe.unet)
    full = unet + _parameter_count(pipe.text_encoder)
    full += _parameter_count(pipe.text_encoder_2)
    full += _parameter_count(pipe.vae)
    print(f"RORem UNet {unet:,} parameters.")
    print(f"Full pipeline {full:,} parameters.")
    return pipe


def _dilate(mask: np.ndarray, size: int) -> np.ndarray:
    """Grow the person hole by size pixels."""
    kernel = np.ones((size, size), dtype=np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


def _composite(
    image: Image.Image,
    painted: np.ndarray,
    hole: np.ndarray,
) -> Image.Image:
    """Paste filled pixels onto the photo and leave the rest unchanged."""
    merged = np.asarray(image).copy()
    merged[hole > 0] = painted[hole > 0]
    return Image.fromarray(merged)


def _fill(
    pipe: AutoPipelineForInpainting,
    image: Image.Image,
    mask: np.ndarray,
    seed: int,
) -> tuple[Image.Image, float]:
    """Inpaint the person hole at 512 and paste it back.

    The mask is resized before the dilation so the halo matches the
    published example. Pixels outside that halo stay original.

    Args:
        pipe: Loaded RORem pipeline.
        image: One RGB photo at its JPEG size.
        mask: Person mask for that photo, 255 on the person.
        seed: Noise seed for this photo.

    Returns:
        The photo with the hole filled, and the RORem seconds. A photo
        with no person is returned unchanged and the time is zero.
    """
    if not (mask > 0).any():
        return image, 0.0
    small = image.resize((RESOLUTION, RESOLUTION), Image.Resampling.LANCZOS)
    small_mask = Image.fromarray(mask).resize(
        (RESOLUTION, RESOLUTION), Image.Resampling.NEAREST
    )
    hole = _dilate(np.asarray(small_mask), DILATE)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    started = time.perf_counter()
    filled = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        height=RESOLUTION,
        width=RESOLUTION,
        image=small,
        mask_image=Image.fromarray(hole),
        guidance_scale=GUIDANCE,
        num_inference_steps=STEPS,
        strength=STRENGTH,
        generator=generator,
    ).images[0]
    seconds = time.perf_counter() - started
    painted = np.asarray(
        filled.resize(image.size, Image.Resampling.LANCZOS)
    )
    native_hole = np.asarray(
        Image.fromarray(hole).resize(image.size, Image.Resampling.NEAREST)
    )
    return _composite(image, painted, native_hole), seconds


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
    """Return the raw frame, the person view, and the RORem fill."""
    return [
        ("Raw", image),
        (
            f"YOLO26\nPerson/all pixels: {_percent(mask):.0f}%",
            _kept(image, mask),
        ),
        ("RORem", filled),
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
        f"YOLO26 person mask, RORem fill, {seconds:.2f} s",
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
    fig.suptitle(
        "RORem person removal on YOLO26 masks",
        fontsize=11,
    )
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Sample one shard, remove the people with RORem, and save PNGs."""
    if not torch.cuda.is_available():
        raise SystemExit("RORem fp16 needs a CUDA GPU.")
    count = _sample_count()
    print(f"Seed {SEED}.")
    samples = _sample_photos(random.Random(SEED), count)
    print("Loading YOLO26 nano.")
    masker = Yolo26PersonMasker()
    pipe = _load_pipe()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[_Sample, np.ndarray, Image.Image]] = []
    elapsed: list[float] = []
    for index, sample in enumerate(samples, start=1):
        image = sample["image"]
        mask = masker([image])[0]
        filled, seconds = _fill(pipe, image, mask, SEED + index)
        path = OUTPUT_DIR / f"sample_{index:02d}.png"
        _save_sample(path, sample, mask, filled, seconds)
        rows.append((sample, mask, filled))
        elapsed.append(seconds)
        print(
            f"{index}/{count} {sample['part']} {sample['name']} "
            f"person {_percent(mask):.0f}%  RORem {seconds:.2f}s "
            f"-> {path.name}"
        )
        del image, mask, filled
        torch.cuda.empty_cache()
    overview = OUTPUT_DIR / "overview.png"
    _save_overview(overview, rows)
    filled_times = [seconds for seconds in elapsed if seconds > 0]
    if filled_times:
        mean = sum(filled_times) / len(filled_times)
        print(f"Mean RORem time {mean:.2f}s over {len(filled_times)} photos.")
    print(f"Wrote {overview}")


if __name__ == "__main__":
    main()
