"""Compare Mask2Former and YOLO26 on fully labeled COCO people.

COCO val photos qualify when they contain one person and all 17 keypoints
are labeled. Each photo is masked with Mask2Former Swin-Large and YOLO26
nano. Recall is the percent of the COCO person the mask includes.
Precision is the percent of predicted person pixels that fall inside the
COCO person. Image coverage is the percent of the photo marked as a person.

The run writes one four-panel PNG per photo, metrics.csv, summary.txt,
and summary.png. summary.txt is the median recall, precision, and image
coverage for both models. summary.png is the histogram of YOLO26 image
coverage minus Mask2Former image coverage on the same photo. Positive
values mean YOLO26 marks more of the frame.

The first run downloads the COCO val keypoints (the annotations zip is
about 241 MB; only the keypoints file is kept) and the two checkpoints.
Requires pycocotools, transformers, ultralytics, and matplotlib. From the
repo root:

    python evaluation/mask_comparison/compare_coco_masks.py
"""

from __future__ import annotations

import csv
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experimentation" / "yolo26"))

ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
KEYPOINTS_MEMBER = "annotations/person_keypoints_val2017.json"
INSTAPOSE_MODEL = "facebook/mask2former-swin-large-coco-instance"
MOBILE_MODEL = "yolo26n-seg.pt"
OUTPUT_DIR = ROOT / "data" / "mask_comparison" / "coco"
_FACE_KEYPOINTS = 5
_BODY_KEYPOINTS = 12
_COLUMNS = (
    "image_id",
    "file_name",
    "mask2former_person_coverage",
    "mask2former_image_coverage",
    "mask2former_precision",
    "yolo_person_coverage",
    "yolo_image_coverage",
    "yolo_precision",
)


class _Metrics(TypedDict):
    """Three percents for one mask on one photo."""

    person_coverage: float
    image_coverage: float
    precision: float


class _Candidate(TypedDict):
    """One qualifying COCO photo and its person annotation."""

    image_id: int
    file_name: str
    url: str
    width: int
    height: int
    ann: dict[str, Any]


class _Row(TypedDict):
    """Metrics for both maskers on one scored photo."""

    image_id: int
    file_name: str
    mask2former: _Metrics
    yolo: _Metrics


def _median(values: Sequence[float]) -> float:
    """Return the average of the two middle values for an even count.

    Args:
        values: One number per scored photo. Must be non-empty.

    Returns:
        The statistical median.
    """
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return (float(ordered[mid - 1]) + float(ordered[mid])) / 2


def _labeled_counts(keypoints: Sequence[float]) -> tuple[int, int]:
    """Count labeled face keypoints and labeled body keypoints.

    Args:
        keypoints: COCO triples [x, y, v] laid out in one flat sequence.

    Returns:
        Labeled face keypoints, then labeled body keypoints. A visibility
        flag above 0 counts as labeled, including occluded keypoints.
    """
    visibilities = [keypoints[index] for index in range(2, len(keypoints), 3)]
    face = sum(value > 0 for value in visibilities[:_FACE_KEYPOINTS])
    body_end = _FACE_KEYPOINTS + _BODY_KEYPOINTS
    body = sum(value > 0 for value in visibilities[_FACE_KEYPOINTS:body_end])
    return face, body


def _fully_labeled_person(
    annotations: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the annotation when the photo has one fully labeled person.

    Args:
        annotations: Person annotations for one image.

    Returns:
        The single annotation when all 5 face keypoints and all 12 body
        keypoints are labeled. None for any other count of people or when
        a keypoint is missing.
    """
    if len(annotations) != 1:
        return None
    ann = annotations[0]
    keypoints = ann.get("keypoints")
    if not keypoints or int(ann.get("num_keypoints", 0)) <= 0:
        return None
    face, body = _labeled_counts(keypoints)
    if face < _FACE_KEYPOINTS or body < _BODY_KEYPOINTS:
        return None
    return ann


def _metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> _Metrics:
    """Score one mask against the COCO person.

    Args:
        prediction: Predicted person mask. Nonzero pixels are the person.
        ground_truth: COCO person mask at the same height and width.

    Returns:
        Person coverage, image coverage, and precision, each as a percent.
        Person coverage is the share of ground-truth person pixels the mask
        includes. Image coverage is the share of the photo marked as a
        person. Precision is the share of predicted person pixels that fall
        inside the ground-truth person. An empty mask scores 0.
    """
    predicted = prediction > 0
    truth = ground_truth > 0
    overlap = int(np.count_nonzero(predicted & truth))
    truth_count = int(np.count_nonzero(truth))
    predicted_count = int(np.count_nonzero(predicted))
    pixel_count = int(predicted.size)
    person_coverage = 0.0 if truth_count == 0 else 100.0 * overlap / truth_count
    if pixel_count == 0:
        image_coverage = 0.0
    else:
        image_coverage = 100.0 * predicted_count / pixel_count
    precision = 0.0 if predicted_count == 0 else 100.0 * overlap / predicted_count
    return {
        "person_coverage": person_coverage,
        "image_coverage": image_coverage,
        "precision": precision,
    }


def _image_coverage_differences(rows: Sequence[_Row]) -> list[float]:
    """Return YOLO26 image coverage minus Mask2Former for each photo.

    Args:
        rows: Scored photos.

    Returns:
        Percentage points. Positive means YOLO26 marks more of the photo.
    """
    return [
        row["yolo"]["image_coverage"] - row["mask2former"]["image_coverage"]
        for row in rows
    ]


def _difference_edges(diffs: Sequence[float]) -> np.ndarray:
    """Return bin edges of width 5 centered on zero.

    Args:
        diffs: Image-coverage differences in percentage points.

    Returns:
        Edges from a multiple of 5 below zero through the matching multiple
        above zero. Zero is always an edge.
    """
    limit = max(abs(value) for value in diffs)
    steps = max(1, int(np.ceil(limit / 5)))
    return np.linspace(-5 * steps, 5 * steps, steps * 2 + 1)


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
        headers={"User-Agent": "PoseSuggestion/coco-mask-compare"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with partial.open("wb") as out:
                shutil.copyfileobj(response, out)
        partial.replace(dest)
    except (urllib.error.URLError, TimeoutError, OSError):
        partial.unlink(missing_ok=True)
        raise


def _keypoints_file(cache: Path) -> Path:
    """Return the COCO val keypoints file, downloading it on first use.

    Args:
        cache: Directory that holds the extracted JSON.

    Returns:
        Path of person_keypoints_val2017.json.

    Raises:
        SystemExit: The annotations zip could not be downloaded or read.
    """
    target = cache / "person_keypoints_val2017.json"
    if target.is_file():
        return target
    zip_path = cache / "annotations_trainval2017.zip"
    partial = target.with_name(target.name + ".partial")
    print("Downloading COCO val annotations.")
    try:
        _download(ANNOTATIONS_URL, zip_path, timeout=120)
        with zipfile.ZipFile(zip_path) as archive:
            with archive.open(KEYPOINTS_MEMBER) as raw, partial.open("wb") as out:
                shutil.copyfileobj(raw, out)
        partial.replace(target)
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        zipfile.BadZipFile,
        KeyError,
    ) as exc:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"Could not download COCO annotations: {exc}") from exc
    finally:
        zip_path.unlink(missing_ok=True)
    return target


def _load_dataset(path: Path) -> tuple[Any, list[_Candidate]]:
    """Load keypoints and keep photos of one fully labeled person.

    Args:
        path: person_keypoints_val2017.json.

    Returns:
        The COCO API object, needed later to rasterize a person mask, and
        the qualifying photos in image-id order.

    Raises:
        RuntimeError: The file has no person category.
    """
    from pycocotools.coco import COCO

    coco = COCO(str(path))
    person_ids = coco.getCatIds(catNms=["person"])
    if not person_ids:
        raise RuntimeError("COCO keypoints file has no person category.")
    candidates: list[_Candidate] = []
    for image_id in sorted(coco.getImgIds()):
        ann_ids = coco.getAnnIds(imgIds=[image_id], catIds=person_ids)
        ann = _fully_labeled_person(coco.loadAnns(ann_ids))
        if ann is None:
            continue
        info = coco.loadImgs([image_id])[0]
        url = info.get("coco_url")
        if not url:
            continue
        candidates.append(
            {
                "image_id": int(info["id"]),
                "file_name": str(info["file_name"]),
                "url": str(url),
                "width": int(info["width"]),
                "height": int(info["height"]),
                "ann": ann,
            }
        )
    return coco, candidates


def _open_image(cache: Path, file_name: str, url: str) -> Image.Image | None:
    """Return one cached RGB photo, or None when the download fails.

    Args:
        cache: Directory of JPEG files named as COCO stored them.
        file_name: COCO file name.
        url: coco_url for that file.

    Returns:
        An RGB image, or None when the file cannot be fetched or decoded.
    """
    cached = cache / file_name
    try:
        if not cached.is_file():
            _download(url, cached, timeout=60)
        with Image.open(cached) as image:
            image.load()
            return image.convert("RGB")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        cached.unlink(missing_ok=True)
        return None


def _kept(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """Keep person pixels and black out the rest of the photo."""
    rgb = np.asarray(image)
    kept = np.zeros_like(rgb)
    kept[mask > 0] = rgb[mask > 0]
    return Image.fromarray(kept)


def _model_title(name: str, metrics: _Metrics) -> str:
    """Return a two-line title with the three percents."""
    return (
        f"{name}\n"
        f"Recall {metrics['person_coverage']:.0f}%  "
        f"Image {metrics['image_coverage']:.0f}%  "
        f"Precision {metrics['precision']:.0f}%"
    )


def _pyplot():
    """Return pyplot with a non-interactive backend."""
    import matplotlib

    if not getattr(_pyplot, "configured", False):
        matplotlib.use("Agg")
        _pyplot.configured = True
    import matplotlib.pyplot as plt

    return plt


def _save_photo(
    path: Path,
    image: Image.Image,
    ground_truth: np.ndarray,
    mask2former: np.ndarray,
    yolo: np.ndarray,
    row: _Row,
    caption: str | None = None,
) -> None:
    """Write raw, ground truth, Mask2Former, and YOLO26 panels.

    Args:
        path: PNG path.
        image: RGB photo.
        ground_truth: Person mask used as the ground truth.
        mask2former: Mask2Former person mask.
        yolo: YOLO26 person mask.
        row: Metrics printed in the model titles.
        caption: Figure title. The default names the COCO photo.
    """
    plt = _pyplot()
    gt_image = _metrics(ground_truth, ground_truth)["image_coverage"]
    panels = [
        ("Raw", image),
        (f"Ground truth\nImage {gt_image:.0f}%", _kept(image, ground_truth)),
        (_model_title("Mask2Former", row["mask2former"]), _kept(image, mask2former)),
        (_model_title("YOLO26", row["yolo"]), _kept(image, yolo)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), layout="constrained")
    for axis, (title, panel) in zip(axes, panels, strict=True):
        axis.imshow(panel)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    if caption is None:
        caption = f"COCO {row['image_id']}  {row['file_name']}"
    fig.suptitle(caption, fontsize=10)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def _write_csv(path: Path, rows: Sequence[_Row]) -> None:
    """Write one metrics row per photo.

    Args:
        path: CSV path.
        rows: Scored photos.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        for row in rows:
            record: dict[str, object] = {
                "image_id": row["image_id"],
                "file_name": row["file_name"],
            }
            pairs = (
                ("mask2former", row["mask2former"]),
                ("yolo", row["yolo"]),
            )
            for name, metrics in pairs:
                record[f"{name}_person_coverage"] = (
                    f"{metrics['person_coverage']:.4f}"
                )
                record[f"{name}_image_coverage"] = (
                    f"{metrics['image_coverage']:.4f}"
                )
                record[f"{name}_precision"] = f"{metrics['precision']:.4f}"
            writer.writerow(record)


def _photos(count: int) -> str:
    """Return a count followed by photo or photos."""
    noun = "photo" if count == 1 else "photos"
    return f"{count} {noun}"


def _summary_lines(rows: Sequence[_Row], skipped: int) -> list[str]:
    """Return the median comparison table for both models.

    Args:
        rows: Scored photos.
        skipped: Photos that were not scored.

    Returns:
        Caption lines, a header, and one row per metric. Difference is
        YOLO26 minus Mask2Former, in percentage points. Recall is the
        person_coverage value.
    """
    header = f"{'Metric':<16}{'Mask2Former':>14}{'YOLO26':>10}{'Difference':>12}"
    lines = [
        f"{_photos(len(rows))} scored. {_photos(skipped)} skipped.",
        "Medians. Difference is YOLO26 minus Mask2Former.",
        "",
        header,
        "-" * len(header),
    ]
    metrics = (
        ("Recall", "person_coverage"),
        ("Precision", "precision"),
        ("Image coverage", "image_coverage"),
    )
    for label, key in metrics:
        mask2former = _median([row["mask2former"][key] for row in rows])
        yolo = _median([row["yolo"][key] for row in rows])
        difference = yolo - mask2former
        lines.append(
            f"{label:<16}{mask2former:>13.1f}%"
            f"{yolo:>9.1f}%{difference:>+12.1f}"
        )
    return lines


def _save_histogram(path: Path, rows: Sequence[_Row]) -> None:
    """Write the YOLO26 minus Mask2Former image-coverage histogram.

    Args:
        path: PNG path.
        rows: Scored photos.
    """
    plt = _pyplot()
    diffs = _image_coverage_differences(rows)
    median = _median(diffs)
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.hist(diffs, bins=_difference_edges(diffs), color="#DD8452")
    axis.axvline(0, color="black", linewidth=0.8, label="Same coverage")
    axis.axvline(
        median,
        color="#4C72B0",
        linestyle="--",
        linewidth=1.2,
        label=f"Median {median:+.1f}",
    )
    axis.set_xlabel("YOLO26 image coverage minus Mask2Former (points)")
    axis.set_ylabel("Photos")
    axis.set_title("Image coverage difference")
    axis.legend(frameon=False)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def _progress(index: int, total: int, row: _Row) -> str:
    """Return one scored-photo line."""
    mask2former = row["mask2former"]
    yolo = row["yolo"]
    return (
        f"{index}/{total} {row['file_name']}  "
        f"Mask2Former recall {mask2former['person_coverage']:.0f}% "
        f"image {mask2former['image_coverage']:.0f}% "
        f"precision {mask2former['precision']:.0f}%  "
        f"YOLO26 recall {yolo['person_coverage']:.0f}% "
        f"image {yolo['image_coverage']:.0f}% "
        f"precision {yolo['precision']:.0f}%"
    )


def main() -> None:
    """Score every fully labeled COCO person and write the comparison."""
    keypoints = _keypoints_file(OUTPUT_DIR / "cache")
    coco, candidates = _load_dataset(keypoints)
    print(f"{len(candidates)} photos have one fully labeled person.")
    if not candidates:
        raise SystemExit("No COCO photos matched the keypoint filter.")
    print("Loading Mask2Former Swin-Large and YOLO26 nano.")
    from person_mask_mask2former import Mask2FormerPersonMasker
    from person_mask_yolo26 import Yolo26PersonMasker

    instapose = Mask2FormerPersonMasker(model_name=INSTAPOSE_MODEL)
    mobile = Yolo26PersonMasker(model_name=MOBILE_MODEL)
    image_dir = OUTPUT_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows: list[_Row] = []
    skipped = 0
    total = len(candidates)
    for index, candidate in enumerate(candidates, start=1):
        image = _open_image(
            OUTPUT_DIR / "cache" / "images",
            candidate["file_name"],
            candidate["url"],
        )
        if image is None:
            skipped += 1
            print(f"{index}/{total} {candidate['file_name']} download failed.")
            continue
        if image.size != (candidate["width"], candidate["height"]):
            skipped += 1
            print(f"{index}/{total} {candidate['file_name']} size does not match COCO.")
            continue
        ground_truth = coco.annToMask(candidate["ann"])
        mask2former = instapose([image])[0]
        yolo = mobile([image])[0]
        row: _Row = {
            "image_id": candidate["image_id"],
            "file_name": candidate["file_name"],
            "mask2former": _metrics(mask2former, ground_truth),
            "yolo": _metrics(yolo, ground_truth),
        }
        _save_photo(
            image_dir / f"{candidate['image_id']:012d}.png",
            image,
            ground_truth,
            mask2former,
            yolo,
            row,
        )
        rows.append(row)
        print(_progress(index, total, row))
    if not rows:
        raise SystemExit("No photos were scored.")
    _write_csv(OUTPUT_DIR / "metrics.csv", rows)
    lines = _summary_lines(rows, skipped)
    summary = OUTPUT_DIR / "summary.txt"
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _save_histogram(OUTPUT_DIR / "summary.png", rows)
    for line in lines:
        print(line)
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
