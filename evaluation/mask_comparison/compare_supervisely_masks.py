"""Compare Mask2Former and YOLO26 on single-person Supervisely photos.

The photos come from the Supervisely Persons sample on GitHub (595
images). A photo is kept when it has no not-marked-people tag and no
neutral polygon, and it shows one person. One person is either a single
person_poly or person_bmp outline, or several outlines tagged
multipart-person. Those pieces are unioned into one mask.

Recall is the percent of that mask the model includes. Precision is the
percent of the predicted mask that falls inside it. Image coverage is the
percent of the photo marked as a person.

The run writes one four-panel PNG per photo, metrics.csv, summary.txt,
and summary.png under data/mask_comparison/supervisely/. The summary
table and histogram match the COCO comparison.

Set SUPERVISELY_PERSONS to an extracted project directory to score a
local copy, including the full 7.3 GB archive, instead of downloading
the sample. The first sample run downloads about 1 GB plus the two
checkpoints. Requires transformers, ultralytics, and matplotlib. From
the repo root:

    python evaluation/mask_comparison/compare_supervisely_masks.py
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experimentation" / "yolo26"))

import compare_coco_masks as coco_masks  # noqa: E402

SAMPLE_URL = (
    "https://github.com/supervisely-ecosystem/persons/archive/refs/heads/master.zip"
)
OUTPUT_DIR = ROOT / "data" / "mask_comparison" / "supervisely"
_PERSON_CLASSES = frozenset({"person_poly", "person_bmp"})
_NOT_MARKED = "not-marked-people"
_MULTIPART = "multipart-person"
_NEUTRAL = "neutral"


def _download(url: str, dest: Path, timeout: float) -> None:
    """Download url to dest. Leave no partial file when the download fails.

    Args:
        url: HTTP address.
        dest: Final file path.
        timeout: Socket timeout in seconds.

    Raises:
        urllib.error.URLError: The server could not be reached.
        TimeoutError: A socket read stalled.
        OSError: The file could not be written.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PoseSuggestion/supervisely-mask-compare"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with partial.open("wb") as out:
                shutil.copyfileobj(response, out)
        partial.replace(dest)
    except (urllib.error.URLError, TimeoutError, OSError):
        partial.unlink(missing_ok=True)
        raise


def _find_project(root: Path) -> Path | None:
    """Return the directory that holds the dataset splits.

    Args:
        root: A project directory or a folder that contains one.

    Returns:
        The project directory, or None when no splits are present.
    """
    if not root.is_dir():
        return None
    if any(root.glob("ds*/ann")):
        return root
    for child in root.iterdir():
        if not child.is_dir():
            continue
        if any(child.glob("ds*/ann")):
            return child
        nested = child / "project"
        if any(nested.glob("ds*/ann")):
            return nested
    return None


def _project_dir() -> Path:
    """Return the Supervisely project, downloading the GitHub sample once.

    Returns:
        Directory that contains the ds* splits.

    Raises:
        SystemExit: The sample could not be downloaded or has no splits.
    """
    chosen = os.environ.get("SUPERVISELY_PERSONS")
    if chosen:
        project = _find_project(Path(chosen))
        if project is None:
            raise SystemExit(f"No Supervisely splits in {chosen}.")
        return project
    cache = OUTPUT_DIR / "cache"
    existing = _find_project(cache)
    if existing is not None:
        return existing
    zip_path = cache / "persons-master.zip"
    print("Downloading the Supervisely Persons sample.")
    staging = cache / "extract"
    try:
        _download(SAMPLE_URL, zip_path, timeout=120)
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(staging)
        project = _find_project(staging)
        if project is None:
            raise SystemExit("The Supervisely sample has no dataset splits.")
        kept = cache / "project"
        if kept.exists():
            shutil.rmtree(kept)
        project.rename(kept)
        return kept
    except (urllib.error.URLError, TimeoutError, OSError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"Could not download Supervisely Persons: {exc}") from exc
    finally:
        zip_path.unlink(missing_ok=True)
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _tag_names(annotation: dict[str, Any]) -> set[str]:
    """Return the image-level tag names."""
    return {str(tag.get("name")) for tag in annotation.get("tags", [])}


def _is_single_person(annotation: dict[str, Any]) -> bool:
    """Return whether the photo is one fully labeled person.

    Args:
        annotation: One Supervisely image annotation.

    Returns:
        True when the photo has no unlabeled people and no neutral region,
        and its person outlines belong to one person.
    """
    tags = _tag_names(annotation)
    if _NOT_MARKED in tags:
        return False
    objects = annotation.get("objects", [])
    if any(obj.get("classTitle") == _NEUTRAL for obj in objects):
        return False
    person_count = sum(obj.get("classTitle") in _PERSON_CLASSES for obj in objects)
    if _MULTIPART in tags:
        return person_count >= 1
    return person_count == 1


def _decode_bitmap(data: str) -> np.ndarray:
    """Decode a Supervisely bitmap into a two-dimensional mask.

    Args:
        data: Base64 string. The payload is a zlib-compressed PNG, or a
            PNG without compression.

    Returns:
        Mask array. Nonzero values belong to the object.

    Raises:
        ValueError: The payload is not a readable image.
    """
    raw = base64.b64decode(data)
    try:
        raw = zlib.decompress(raw)
    except zlib.error:
        pass
    with Image.open(io.BytesIO(raw)) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        array = array.max(axis=2)
    return array


def _paste_bitmap(canvas: np.ndarray, mask: np.ndarray, origin: list[Any]) -> None:
    """Paint one bitmap onto the full-image canvas.

    Args:
        canvas: Destination mask, changed in place.
        mask: Bitmap values. Nonzero pixels are the person.
        origin: Left and top of the bitmap, in image pixels.
    """
    left = int(origin[0])
    top = int(origin[1])
    height, width = mask.shape[:2]
    y_start = max(top, 0)
    x_start = max(left, 0)
    y_stop = min(top + height, canvas.shape[0])
    x_stop = min(left + width, canvas.shape[1])
    if y_stop <= y_start or x_stop <= x_start:
        return
    source = mask[y_start - top:y_stop - top, x_start - left:x_stop - left]
    view = canvas[y_start:y_stop, x_start:x_stop]
    view[source > 0] = 255


def _paint_polygon(canvas: np.ndarray, obj: dict[str, Any]) -> None:
    """Paint one polygon, including holes, onto the canvas.

    Args:
        canvas: Destination mask, changed in place.
        obj: Supervisely polygon object.
    """
    points = obj.get("points", {})
    exterior = points.get("exterior", [])
    if len(exterior) < 3:
        return
    width = canvas.shape[1]
    height = canvas.shape[0]
    overlay = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(overlay)
    draw.polygon([(int(x), int(y)) for x, y in exterior], fill=255)
    for hole in points.get("interior", []):
        if len(hole) >= 3:
            draw.polygon([(int(x), int(y)) for x, y in hole], fill=0)
    canvas[np.asarray(overlay) > 0] = 255


def _person_mask(annotation: dict[str, Any]) -> np.ndarray:
    """Rasterize every person outline in one annotation.

    Args:
        annotation: One Supervisely image annotation.

    Returns:
        A uint8 mask at the annotation size. Person pixels are 255.
    """
    size = annotation["size"]
    canvas = np.zeros((int(size["height"]), int(size["width"])), dtype=np.uint8)
    for obj in annotation.get("objects", []):
        if obj.get("classTitle") not in _PERSON_CLASSES:
            continue
        if obj.get("geometryType") == "bitmap":
            bitmap = obj["bitmap"]
            _paste_bitmap(canvas, _decode_bitmap(bitmap["data"]), bitmap["origin"])
        elif obj.get("geometryType") == "polygon":
            _paint_polygon(canvas, obj)
    return canvas


def _single_person_photos(project: Path) -> list[tuple[Path, Path, dict[str, Any]]]:
    """Return the kept photos in dataset and file order.

    Args:
        project: Directory that holds the ds* splits.

    Returns:
        Image path, annotation path, and parsed annotation for each kept
        photo.
    """
    chosen = []
    annotation_paths = sorted(project.glob("ds*/ann/*.json"))
    for annotation_path in annotation_paths:
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        if not _is_single_person(annotation):
            continue
        file_name = annotation_path.name.removesuffix(".json")
        image_path = annotation_path.parent.parent / "img" / file_name
        chosen.append((image_path, annotation_path, annotation))
    return chosen


def _open_image(path: Path) -> Image.Image | None:
    """Return one RGB photo, or None when the file cannot be decoded.

    Args:
        path: Image path.

    Returns:
        An RGB image, or None when the file is missing or unreadable.
    """
    try:
        with Image.open(path) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, ValueError):
        return None


def main() -> None:
    """Score every single-person Supervisely photo and write the comparison."""
    project = _project_dir()
    photos = _single_person_photos(project)
    print(f"{len(photos)} photos have one labeled person.")
    if not photos:
        raise SystemExit("No Supervisely photos matched the single-person filter.")
    print("Loading Mask2Former Swin-Large and YOLO26 nano.")
    from person_mask_mask2former import Mask2FormerPersonMasker
    from person_mask_yolo26 import Yolo26PersonMasker

    instapose = Mask2FormerPersonMasker(model_name=coco_masks.INSTAPOSE_MODEL)
    mobile = Yolo26PersonMasker(model_name=coco_masks.MOBILE_MODEL)
    image_dir = OUTPUT_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows: list[coco_masks._Row] = []
    skipped = 0
    total = len(photos)
    for index, (image_path, _annotation_path, annotation) in enumerate(photos, start=1):
        image = _open_image(image_path)
        if image is None:
            skipped += 1
            print(f"{index}/{total} {image_path.name} could not be opened.")
            continue
        ground_truth = _person_mask(annotation)
        if ground_truth.shape != (image.height, image.width):
            skipped += 1
            print(f"{index}/{total} {image_path.name} size does not match.")
            continue
        if not np.any(ground_truth):
            skipped += 1
            print(f"{index}/{total} {image_path.name} has an empty person mask.")
            continue
        mask2former = instapose([image])[0]
        yolo = mobile([image])[0]
        row: coco_masks._Row = {
            "image_id": index,
            "file_name": image_path.name,
            "mask2former": coco_masks._metrics(mask2former, ground_truth),
            "yolo": coco_masks._metrics(yolo, ground_truth),
        }
        coco_masks._save_photo(
            image_dir / f"{index:04d}_{image_path.stem}.png",
            image,
            ground_truth,
            mask2former,
            yolo,
            row,
            caption=f"Supervisely  {image_path.name}",
        )
        rows.append(row)
        print(coco_masks._progress(index, total, row))
        del image, ground_truth, mask2former, yolo
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not rows:
        raise SystemExit("No photos were scored.")
    coco_masks._write_csv(OUTPUT_DIR / "metrics.csv", rows)
    lines = coco_masks._summary_lines(rows, skipped)
    summary = OUTPUT_DIR / "summary.txt"
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    coco_masks._save_histogram(OUTPUT_DIR / "summary.png", rows)
    for line in lines:
        print(line)
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
