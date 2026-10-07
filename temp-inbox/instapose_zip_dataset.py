"""Batches of JPEGs streamed from the InstaPose zip shards.

The shards live in the public Hugging Face dataset
``JeffL2019/D2KPoseDataset``. One shard is downloaded at a time. JPEGs are
decoded into the open batch, then that shard is deleted before the next
download. A batch that starts at the end of one shard finishes with photos
from the next shard.
"""

from __future__ import annotations

import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict

from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset

REPO_ID = "JeffL2019/D2KPoseDataset"
REPO_TYPE = "dataset"
_JPEG_SUFFIXES = {".jpg", ".jpeg"}


class InstaPoseBatch(TypedDict):
    """One batch of photos from the InstaPose zip shards."""

    image: list[Image.Image]
    name: list[str]
    part: list[str]


def _jpeg_members(archive: zipfile.ZipFile) -> list[str]:
    """Return JPEG member names in sorted order."""
    names = [
        name
        for name in archive.namelist()
        if not name.endswith("/")
        and Path(name).suffix.lower() in _JPEG_SUFFIXES
    ]
    names.sort()
    return names


def _read_jpeg(archive: zipfile.ZipFile, member: str) -> Image.Image:
    """Decode one JPEG into an RGB image that no longer needs the zip."""
    with archive.open(member) as raw:
        with Image.open(raw) as image:
            image.load()
            return image.convert("RGB")


def _seal(pending: list[tuple[Image.Image, str, str]]) -> InstaPoseBatch:
    """Turn pending photos into a batch and leave the pending list behind."""
    return {
        "image": [image for image, _name, _part in pending],
        "name": [name for _image, name, _part in pending],
        "part": [part for _image, _name, part in pending],
    }


class InstaPoseZipDataset(IterableDataset[InstaPoseBatch]):
    """Iterable batches of JPEGs from the InstaPose Hugging Face zip shards.

    Args:
        batch_size: How many photos to put in a batch. The last batch can
            be shorter when the repo runs out.

    Each step yields one batch. Photos keep the width and height stored in
    the JPEG. ``part`` is the shard stem, for example
    ``instapose_img_247k_part_01``.
    """

    def __init__(self, batch_size: int = 8) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError(f"batch_size must be an int. Got {batch_size!r}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1. Got {batch_size}.")
        super().__init__()
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[InstaPoseBatch]:
        shard_names = sorted(
            name
            for name in list_repo_files(REPO_ID, repo_type=REPO_TYPE)
            if name.lower().endswith(".zip")
        )
        pending: list[tuple[Image.Image, str, str]] = []
        for filename in shard_names:
            with tempfile.TemporaryDirectory(prefix="instapose-zip-") as shard_dir:
                downloaded = hf_hub_download(
                    REPO_ID,
                    filename,
                    repo_type=REPO_TYPE,
                    cache_dir=shard_dir,
                )
                part = Path(filename).stem
                with zipfile.ZipFile(downloaded) as archive:
                    for member in _jpeg_members(archive):
                        pending.append(
                            (_read_jpeg(archive, member), Path(member).name, part)
                        )
                        if len(pending) == self.batch_size:
                            sealed = _seal(pending)
                            pending = []
                            yield sealed
                            # Release this batch before the next photo is decoded.
                            sealed = None
        if pending:
            yield _seal(pending)


def _return_batch(batch: InstaPoseBatch) -> InstaPoseBatch:
    """Return a batch the dataset already sealed."""
    return batch


def instapose_zip_loader(batch_size: int = 8) -> DataLoader[InstaPoseBatch]:
    """Return a loader whose steps are batches from :class:`InstaPoseZipDataset`.

    Args:
        batch_size: How many photos to put in a batch.

    Returns:
        A ``DataLoader`` that yields each batch dict as the dataset built it.
        Workers stay at 0 so a single process downloads one shard at a time.
    """
    dataset = InstaPoseZipDataset(batch_size=batch_size)
    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
        collate_fn=_return_batch,
    )
