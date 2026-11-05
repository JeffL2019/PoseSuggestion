"""
Streams batches of photos from the InstaPose dataset on Hugging Face.

The dataset (JeffL2019/D2KPoseDataset) is split into ten zip files. They are
downloaded one at a time, and each is deleted before the next one starts, so
the full dataset never sits on disk. Set HF_TOKEN in the environment first.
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
    """
    One batch of photos. The three lists line up by index.

    Attributes:
        image (list[Image.Image]): RGB photos at their original size.
        name (list[str]): File name of each photo.
        part (list[str]): Zip file each photo came from, e.g. instapose_img_247k_part_01.
    """

    image: list[Image.Image]
    name: list[str]
    part: list[str]


def _jpeg_members(archive: zipfile.ZipFile) -> list[str]:
    """Return the JPEG file names inside a zip, sorted."""
    names = [
        name
        for name in archive.namelist()
        if not name.endswith("/")
        and Path(name).suffix.lower() in _JPEG_SUFFIXES
    ]
    names.sort()
    return names


def _read_jpeg(archive: zipfile.ZipFile, member: str) -> Image.Image:
    """
    Read one JPEG from the zip as an RGB image.

    image.load() copies the pixels into memory so the photo still works after the zip is closed.
    """
    with archive.open(member) as raw:
        with Image.open(raw) as image:
            image.load()
            return image.convert("RGB")


def _seal(pending: list[tuple[Image.Image, str, str]]) -> InstaPoseBatch:
    """Turn a list of (image, name, part) tuples into one batch."""
    return {
        "image": [image for image, _name, _part in pending],
        "name": [name for _image, name, _part in pending],
        "part": [part for _image, _name, part in pending],
    }


class InstaPoseZipDataset(IterableDataset[InstaPoseBatch]):
    """
    Yields batches of photos from the zip files, in order.

    If a zip runs out before a batch is full, the batch is finished with photos from the next zip.

    Attributes:
        batch_size (int): Photos per batch. The last batch can be smaller.
    """

    def __init__(self, batch_size: int = 8) -> None:
        """
        Args:
            batch_size (int): Photos per batch, at least 1.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError(f"batch_size must be an int. Got {batch_size!r}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1. Got {batch_size}.")
        super().__init__()
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[InstaPoseBatch]:
        """
        Yields:
            InstaPoseBatch: The next batch of photos.
        """
        shard_names = sorted(
            name
            for name in list_repo_files(REPO_ID, repo_type=REPO_TYPE)
            if name.lower().endswith(".zip")
        )
        pending: list[tuple[Image.Image, str, str]] = []
        for filename in shard_names:
            # The temporary folder (and the zip in it) is deleted when this zip is finished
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
                            # Free the batch before reading more photos, to keep memory low
                            sealed = None
        if pending:
            yield _seal(pending)


def _return_batch(batch: InstaPoseBatch) -> InstaPoseBatch:
    """
    Pass a batch through unchanged.

    The dataset already builds the batches, so the DataLoader must not group them again.
    """
    return batch


def instapose_zip_loader(batch_size: int = 8) -> DataLoader[InstaPoseBatch]:
    """
    Create a loader that streams the InstaPose photos in batches.

    One worker is used so only one zip is downloaded at a time.

    Args:
        batch_size (int): Photos per batch.

    Returns:
        DataLoader: Each step gives one InstaPoseBatch.
    """
    dataset = InstaPoseZipDataset(batch_size=batch_size)
    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
        collate_fn=_return_batch,
    )
