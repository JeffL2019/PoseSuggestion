"""Tests for the InstaPose zip dataset. No network and no model weights."""

from __future__ import annotations

import io
import shutil
import sys
import types
import zipfile
from pathlib import Path

import pytest
from PIL import Image

_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))


def _ensure_huggingface_hub_importable() -> None:
    """Satisfy the dataset import without installing huggingface_hub."""
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        fake = types.ModuleType("huggingface_hub")
        fake.hf_hub_download = None
        fake.list_repo_files = None
        sys.modules["huggingface_hub"] = fake


_ensure_huggingface_hub_importable()

import instapose_zip_dataset as instapose  # noqa: E402


def _jpeg_bytes(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _pixel(payload: bytes) -> tuple[int, int, int]:
    with Image.open(io.BytesIO(payload)) as image:
        loaded = image.convert("RGB")
        red, green, blue = loaded.getpixel((0, 0))
    return int(red), int(green), int(blue)


def _write_zip(path: Path, members: list[tuple[str, bytes]]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members:
            archive.writestr(name, payload)


def _install_hub(
    monkeypatch: pytest.MonkeyPatch,
    shards: dict[str, Path],
    events: list[tuple[str, str, str]],
) -> None:
    """Point Hub calls at local zips and record download order."""

    def list_files(repo_id: str, repo_type: str | None = None) -> list[str]:
        assert repo_id == instapose.REPO_ID
        assert repo_type == instapose.REPO_TYPE
        events.append(("list", "", ""))
        return list(shards)

    def download(
        repo_id: str,
        filename: str,
        repo_type: str | None = None,
        cache_dir: str | None = None,
    ) -> str:
        assert repo_id == instapose.REPO_ID
        assert repo_type == instapose.REPO_TYPE
        assert cache_dir is not None
        downloads = [event for event in events if event[0] == "download"]
        if downloads:
            assert not Path(downloads[-1][2]).exists()
        events.append(("download", filename, cache_dir))
        destination = Path(cache_dir) / Path(filename).name
        shutil.copyfile(shards[filename], destination)
        return str(destination)

    monkeypatch.setattr(instapose, "list_repo_files", list_files)
    monkeypatch.setattr(instapose, "hf_hub_download", download)


def test_batches_span_shards_and_shards_are_deleted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A short shard is deleted, then the next shard fills the batch."""
    part_01 = "instapose_img_247k_part_01.zip"
    part_02 = "instapose_img_247k_part_02.zip"
    _write_zip(
        tmp_path / part_01,
        [
            ("a.jpg", _jpeg_bytes((8, 8), (255, 0, 0))),
            ("b.jpg", _jpeg_bytes((8, 8), (0, 255, 0))),
            ("c.jpg", _jpeg_bytes((8, 8), (0, 0, 255))),
        ],
    )
    _write_zip(
        tmp_path / part_02,
        [
            ("d.jpg", _jpeg_bytes((6, 4), (255, 255, 0))),
            ("e.jpg", _jpeg_bytes((6, 4), (0, 255, 255))),
        ],
    )
    events: list[tuple[str, str, str]] = []
    _install_hub(
        monkeypatch,
        {part_02: tmp_path / part_02, part_01: tmp_path / part_01},
        events,
    )

    batches = list(instapose.instapose_zip_loader(batch_size=4))

    assert [event[1] for event in events if event[0] == "download"] == [
        part_01,
        part_02,
    ]
    assert sum(event[0] == "list" for event in events) == 1
    assert batches[0]["name"] == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert batches[0]["part"] == [
        "instapose_img_247k_part_01",
        "instapose_img_247k_part_01",
        "instapose_img_247k_part_01",
        "instapose_img_247k_part_02",
    ]
    assert [image.size for image in batches[0]["image"]] == [
        (8, 8),
        (8, 8),
        (8, 8),
        (6, 4),
    ]
    assert batches[1]["name"] == ["e.jpg"]
    assert batches[1]["part"] == ["instapose_img_247k_part_02"]
    assert all(not Path(event[2]).exists() for event in events if event[2])


def test_only_the_open_batch_is_decoded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Stopping after one batch leaves the rest of the shard unread."""
    filename = "instapose_img_247k_part_01.zip"
    _write_zip(
        tmp_path / filename,
        [
            (f"{index}.jpg", _jpeg_bytes((4, 4), (index, 0, 0)))
            for index in range(5)
        ],
    )
    events: list[tuple[str, str, str]] = []
    _install_hub(monkeypatch, {filename: tmp_path / filename}, events)
    opens = {"count": 0}
    real_open = Image.open

    def counting_open(*args: object, **kwargs: object) -> Image.Image:
        opens["count"] += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(instapose.Image, "open", counting_open)
    iterator = iter(instapose.InstaPoseZipDataset(batch_size=2))
    batch = next(iterator)

    assert opens["count"] == 2
    assert batch["name"] == ["0.jpg", "1.jpg"]
    iterator.close()
    assert not Path(events[-1][2]).exists()


def test_photos_keep_their_jpeg_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    filename = "instapose_img_247k_part_01.zip"
    _write_zip(
        tmp_path / filename,
        [
            ("b_tall.jpg", _jpeg_bytes((4, 6), (40, 50, 60))),
            ("a_wide.jpg", _jpeg_bytes((8, 8), (10, 20, 30))),
        ],
    )
    events: list[tuple[str, str, str]] = []
    _install_hub(monkeypatch, {filename: tmp_path / filename}, events)

    batch = next(iter(instapose.InstaPoseZipDataset(batch_size=2)))

    assert batch["name"] == ["a_wide.jpg", "b_tall.jpg"]
    assert [image.size for image in batch["image"]] == [(8, 8), (4, 6)]
    assert all(image.mode == "RGB" for image in batch["image"])


def test_pixels_survive_after_the_shard_is_deleted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    filename = "instapose_img_247k_part_01.zip"
    payload = _jpeg_bytes((8, 8), (255, 0, 0))
    expected = _pixel(payload)
    _write_zip(tmp_path / filename, [("red.jpg", payload)])
    events: list[tuple[str, str, str]] = []
    _install_hub(monkeypatch, {filename: tmp_path / filename}, events)

    batch = next(iter(instapose.InstaPoseZipDataset(batch_size=8)))

    assert not Path(events[-1][2]).exists()
    assert batch["image"][0].getpixel((0, 0)) == expected
    assert batch["name"] == ["red.jpg"]
    assert batch["part"] == ["instapose_img_247k_part_01"]


def test_module_does_not_reference_the_person_masker() -> None:
    source = Path(instapose.__file__).read_text(encoding="utf-8")
    assert "person_mask_mask2former" not in source
    assert "Mask2Former" not in source
