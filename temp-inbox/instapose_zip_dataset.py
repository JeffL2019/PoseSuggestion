"""Batches of JPEGs streamed from the InstaPose zip shards.

The shards are the Hugging Face dataset ``JeffL2019/D2KPoseDataset``. One
shard is downloaded at a time, its JPEGs are decoded into the open batch,
and the shard is deleted before the next download. A batch that starts at
the end of one shard finishes with photos from the next shard. The Hub
client reads ``HF_TOKEN`` from the environment when it is set.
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
    """One finished batch of InstaPose photos.

    Attributes:
        image: RGB photos at the size stored in each JPEG.
        name: JPEG filename for each photo, in the same order as ``image``.
        part: Shard stem for each photo, such as
            ``instapose_img_247k_part_01``, in the same order as ``image``.
    """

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
    """Decode one JPEG into an RGB image independent of the archive.

    ``Image.load`` copies the pixels before the archive entry is closed.
    """
    with archive.open(member) as raw:
        with Image.open(raw) as image:
            image.load()
            return image.convert("RGB")


def _seal(pending: list[tuple[Image.Image, str, str]]) -> InstaPoseBatch:
    """Copy the pending photos into one batch dict."""
    return {
        "image": [image for image, _name, _part in pending],
        "name": [name for _image, name, _part in pending],
        "part": [part for _image, _name, part in pending],
    }


class InstaPoseZipDataset(IterableDataset[InstaPoseBatch]):
    """Finished batches from the InstaPose zip shards on Hugging Face.

    Photos keep the JPEG size. When a shard ends before the batch is full,
    the next shard completes it. That first shard is deleted before the
    next download starts.

    Attributes:
        batch_size: Photos per batch. The last batch can be shorter.
    """

    def __init__(self, batch_size: int = 8) -> None:
        """Set how many photos each batch holds.

        Args:
            batch_size: Photos per batch. Must be an integer of at least 1.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError(f"batch_size must be an int. Got {batch_size!r}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1. Got {batch_size}.")
        super().__init__()
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[InstaPoseBatch]:
        """Yield batches in shard order.

        Yields:
            An :class:`InstaPoseBatch`. A batch may contain the tail of one
            shard and the head of the next. Photos keep their JPEG size.
        """
        shard_names = sorted(
            name
            for name in list_repo_files(REPO_ID, repo_type=REPO_TYPE)
            if name.lower().endswith(".zip")
        )
        pending: list[tuple[Image.Image, str, str]] = []
        for filename in shard_names:
            # Removed when this shard is exhausted, before the next download.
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
    """Return a batch the dataset already built.

    With ``batch_size=None`` the DataLoader still calls this on each yielded
    item. Collating again would nest the batch.
    """
    return batch


def instapose_zip_loader(batch_size: int = 8) -> DataLoader[InstaPoseBatch]:
    """Return a loader of finished batches from :class:`InstaPoseZipDataset`.

    The dataset already groups photos, so the loader does not group them
    again. One worker keeps the download to a single shard at a time.

    Args:
        batch_size: Photos per batch.

    Returns:
        A ``DataLoader`` whose steps are :class:`InstaPoseBatch` dicts.
    """
    dataset = InstaPoseZipDataset(batch_size=batch_size)
    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
        collate_fn=_return_batch,
    )
