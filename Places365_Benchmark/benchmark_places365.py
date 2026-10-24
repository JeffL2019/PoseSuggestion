"""Compare Telea and diffusion inpainting on labeled Places365 images."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import birder
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont, ImageOps
from birder.inference.classification import infer_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "temp-inbox"))
sys.path.insert(0, str(PROJECT_ROOT / "Telea_Inpainting"))

from Diffusion.diffusion_inpainting import DiffusionInpainter
from inpainting import telea_inpaint
from person_mask_mask2former import Mask2FormerPersonMasker

PLACES365_MODEL_REPO = "kakilangit/resnet50places365"
PLACES365_LABELS_FILE = "places365_labels_official.txt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_PROMPT = (
    "a natural continuation of the existing scene, matching its surfaces, "
    "lighting, colors, and perspective, with no people"
)
DEFAULT_NEGATIVE_PROMPT = "person, people, human, body, face, clothing, figure"


def load_places365_model(
    device: str,
) -> tuple[torch.nn.Module, Any, list[str]]:
    """Load a Places365 image classifier and its class names."""
    model_path = Path.home() / ".cache" / "birder" / (
        "rope_vit_reg4_b14_capi-places365.pt"
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model, model_info = birder.load_pretrained_model(
        "rope_vit_reg4_b14_capi-places365",
        dst=model_path,
        inference=True,
    )
    model.to(device).eval()
    labels_path = hf_hub_download(
        PLACES365_MODEL_REPO, filename=PLACES365_LABELS_FILE
    )
    with Path(labels_path).open(encoding="utf-8") as file:
        labels = [line.strip() for line in file if line.strip()]
    if len(labels) != 365:
        raise ValueError(
            f"Expected 365 Places365 class labels, got {len(labels)} in {labels_path}."
        )
    size = birder.get_size_from_signature(model_info.signature)
    preprocess = birder.classification_transform(size, model_info.rgb_stats)
    return model, preprocess, labels


def load_places365_samples(
    image_root: Path, labels_file: Path, limit: int | None, seed: int
) -> list[tuple[Path, int, str]]:
    """Read the official Places365 validation list and select a fixed subset."""
    root = image_root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Places365 image directory not found: {root}")
    if not labels_file.is_file():
        raise FileNotFoundError(f"Places365 labels file not found: {labels_file}")

    samples: list[tuple[Path, int, str]] = []
    with labels_file.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 2:
                raise ValueError(
                    f"Expected '<relative-image-path> <class-index>' in "
                    f"{labels_file}:{line_number}."
                )
            relative = Path(fields[0].replace("/", "\\").lstrip("\\"))
            try:
                class_index = int(fields[1])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid class index in {labels_file}:{line_number}."
                ) from exc
            if not 0 <= class_index < 365:
                raise ValueError(
                    f"Places365 class index must be between 0 and 364 in "
                    f"{labels_file}:{line_number}."
                )

            candidates = [root / relative]
            if relative.parts and relative.parts[0].lower() in {
                "val_256",
                "val",
                "validation",
            }:
                candidates.append(root.joinpath(*relative.parts[1:]))
            image_path = next(
                (candidate.resolve() for candidate in candidates if candidate.is_file()),
                None,
            )
            if image_path is None:
                raise FileNotFoundError(
                    f"Places365 image from {labels_file}:{line_number} was not found. "
                    f"Tried: {', '.join(str(p) for p in candidates)}"
                )
            if not image_path.is_relative_to(root):
                raise ValueError(
                    f"Image path on line {line_number} resolves outside {root}."
                )
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            samples.append((image_path, class_index, str(relative)))

    if not samples:
        raise ValueError(f"No supported images listed in {labels_file}.")
    if limit is not None and len(samples) > limit:
        random.Random(seed).shuffle(samples)
        samples = samples[:limit]
    return samples


def load_test_data_samples(
    image_root: Path, limit: int | None
) -> list[tuple[Path, None, str]]:
    """Load original photos from the project's local inpainting test-data folder."""
    root = image_root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Test image directory not found: {root}")
    samples = []
    for path in sorted(root.rglob("*")):
        if (
            not path.is_file()
            or path.suffix.lower() not in IMAGE_EXTENSIONS
            or path.stem.lower().endswith(("_inpainted", "_mask"))
        ):
            continue
        samples.append((path, None, str(path.relative_to(root))))
    if not samples:
        raise ValueError(f"No original test images found in {root}.")
    if limit is not None:
        samples = samples[:limit]
    return samples


def load_huggingface_samples(
    output_root: Path, limit: int
) -> list[tuple[Path, None, str]]:
    """Load a bounded number of photos from the project's InstaPose dataset."""
    from instapose_zip_dataset import InstaPoseZipDataset

    input_root = output_root / "source_images"
    input_root.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        path
        for path in input_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    samples: list[tuple[Path, None, str]] = [
        (path, None, str(path.relative_to(input_root)))
        for path in existing[:limit]
    ]
    if len(samples) == limit:
        return samples

    seen = {sample[2].replace("\\", "/") for sample in samples}
    dataset_iterator = iter(InstaPoseZipDataset(batch_size=1))
    try:
        for batch in dataset_iterator:
            image = batch["image"][0]
            name = batch["name"][0]
            part = batch["part"][0]
            relative_name = f"{part}/{name}"
            if relative_name in seen:
                continue
            image_path = input_root / part / name
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(image_path)
            samples.append((image_path, None, relative_name))
            seen.add(relative_name)
            print(f"[downloaded {len(samples)}/{limit}] {relative_name}")
            if len(samples) == limit:
                break
    finally:
        close = getattr(dataset_iterator, "close", None)
        if close is not None:
            close()
    if not samples:
        raise ValueError("The Hugging Face InstaPose dataset returned no images.")
    return samples


def save_comparison_sheets(
    rows: list[dict[str, Any]],
    output_root: Path,
    images_per_sheet: int = 8,
) -> None:
    """Save a triptych per image and paginated contact sheets."""
    tile_width = 360
    image_height = 250
    heading_height = 42
    caption_height = 54
    tile_height = heading_height + image_height + caption_height
    methods = (
        ("Original", "original_top1_label", "original_top1_confidence", None),
        ("Telea", "telea_top1_label", "telea_top1_confidence", "telea"),
        (
            "Diffusion",
            "diffusion_top1_label",
            "diffusion_top1_confidence",
            "diffusion",
        ),
    )
    comparison_dir = output_root / "comparisons"
    individual_dir = comparison_dir / "individual"
    individual_dir.mkdir(parents=True, exist_ok=True)
    tiles: list[Image.Image] = []
    font = ImageFont.load_default(size=16)

    def fit_text(text: str, draw: ImageDraw.ImageDraw) -> str:
        while draw.textbbox((0, 0), text, font=font)[2] > tile_width - 20:
            text = text[:-4].rstrip() + "..."
        return text

    for row_index, row in enumerate(rows):
        tiles_for_row: list[Image.Image] = []
        relative = Path(row["image"].replace("/", "\\"))
        for title, label_key, confidence_key, result_subdir in methods:
            if result_subdir is None:
                image_path = output_root / "source_images" / relative
                if not image_path.is_file():
                    image_path = Path(row["_source_path"])
            else:
                image_path = (
                    output_root / result_subdir / relative
                ).with_suffix(".png")
            canvas = Image.new(
                "RGB", (tile_width, tile_height), color=(255, 255, 255)
            )
            draw = ImageDraw.Draw(canvas)
            header = fit_text(
                f"{title} - {Path(row['image']).name}",
                draw,
            )
            draw.text(
                (10, 10),
                header,
                fill=(0, 0, 0),
                font=font,
            )
            label = row[label_key]
            confidence = row[confidence_key]
            if result_subdir == "diffusion" and row.get("diffusion_error"):
                draw.text(
                    (10, heading_height + 30),
                    "Not generated: safety checker flagged output",
                    fill=(140, 0, 0),
                    font=font,
                )
                label = "unavailable (safety checker)"
                confidence = None
            else:
                with Image.open(image_path) as opened:
                    photo = opened.convert("RGB")
                fitted = ImageOps.contain(
                    photo, (tile_width - 16, image_height - 8)
                )
                canvas.paste(
                    fitted,
                    (
                        (tile_width - fitted.width) // 2,
                        heading_height + (image_height - fitted.height) // 2,
                    ),
                )
            draw.text(
                (10, heading_height + image_height + 4),
                fit_text(f"Scene: {label}", draw),
                fill=(0, 0, 0),
                font=font,
            )
            draw.text(
                (10, heading_height + image_height + 25),
                (
                    "Top-1 confidence: unavailable"
                    if confidence is None
                    else f"Top-1 confidence: {float(confidence):.3f}"
                ),
                fill=(0, 0, 0),
                font=font,
            )
            tiles_for_row.append(canvas)

        triptych = Image.new(
            "RGB", (tile_width * len(methods), tile_height), color=(220, 220, 220)
        )
        for column, tile in enumerate(tiles_for_row):
            triptych.paste(tile, (column * tile_width, 0))
        safe_stem = Path(row["image"]).stem
        triptych.save(individual_dir / f"{row_index + 1:03d}_{safe_stem}.jpg")
        tiles.append(triptych)

    for page_start in range(0, len(tiles), images_per_sheet):
        page_tiles = tiles[page_start : page_start + images_per_sheet]
        sheet = Image.new(
            "RGB",
            (tile_width * len(methods), tile_height * len(page_tiles)),
            color=(220, 220, 220),
        )
        for row_index, tile in enumerate(page_tiles):
            sheet.paste(tile, (0, row_index * tile_height))
        page_number = page_start // images_per_sheet + 1
        sheet.save(comparison_dir / f"contact_sheet_{page_number:03d}.jpg")


def _synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def classify(
    model: torch.nn.Module,
    preprocess: Any,
    images: Sequence[Image.Image],
    labels: Sequence[str],
) -> list[dict[str, Any]]:
    predictions = []
    for image in images:
        probabilities, _embedding = infer_image(
            model,
            image.convert("RGB"),
            preprocess,
        )
        probabilities = np.asarray(probabilities, dtype=np.float32)[0]
        classes = np.argsort(probabilities)[-5:][::-1]
        predictions.append(
            {
                "top1": int(classes[0]),
                "top1_label": labels[int(classes[0])],
                "top1_confidence": float(probabilities[classes[0]]),
                "top5": [int(class_index) for class_index in classes],
                "top5_labels": [labels[int(class_index)] for class_index in classes],
            }
        )
    return predictions


def _accuracy(predictions: list[dict[str, Any]], targets: list[int], k: int) -> float:
    return sum(
        target in prediction["top5"][:k]
        for prediction, target in zip(predictions, targets, strict=True)
    ) / len(targets)


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def run_benchmark(args: argparse.Namespace) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if args.source == "places365":
        samples = load_places365_samples(
            args.data_root, args.labels, args.limit, args.seed
        )
    elif args.source == "huggingface":
        samples = load_huggingface_samples(output_root, args.limit)
    else:
        samples = load_test_data_samples(args.data_root, args.limit)

    print(f"Using device: {device}")
    print(f"Selected {len(samples)} image(s) from {args.source}")
    print("Loading person-mask model...")
    masker = Mask2FormerPersonMasker(device=device)
    print("Loading Telea and diffusion inpainting...")
    diffusion_inpainter = DiffusionInpainter(device=device)
    print("Loading Places365 scene classifier...")
    classifier, preprocess, class_labels = load_places365_model(device)

    rows: list[dict[str, Any]] = []
    all_targets: list[int] = []
    baseline_predictions: list[dict[str, Any]] = []
    telea_predictions: list[dict[str, Any]] = []
    diffusion_predictions: list[dict[str, Any]] = []
    diffusion_targets: list[int] = []
    telea_seconds: list[float] = []
    diffusion_seconds: list[float] = []
    successful_diffusion_seconds: list[float] = []

    telea_dir = output_root / "telea"
    diffusion_dir = output_root / "diffusion"
    telea_dir.mkdir(parents=True, exist_ok=True)
    diffusion_dir.mkdir(parents=True, exist_ok=True)

    for index, (image_path, target, relative_name) in enumerate(samples, 1):
        with Image.open(image_path) as opened:
            original = opened.convert("RGB")
        mask = masker([original])[0]
        if args.dilation > 0 and np.any(mask):
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (args.dilation, args.dilation)
            )
            mask = cv2.dilate(mask, kernel, iterations=1)

        image_bgr = cv2.cvtColor(np.asarray(original), cv2.COLOR_RGB2BGR)
        _synchronize(device)
        start = time.perf_counter()
        telea_bgr = telea_inpaint(image_bgr, mask, args.radius)
        _synchronize(device)
        telea_elapsed = time.perf_counter() - start
        telea_image = Image.fromarray(cv2.cvtColor(telea_bgr, cv2.COLOR_BGR2RGB))

        batch = {
            "image": [original],
            "name": [image_path.name],
            "part": [image_path.parent.name],
        }
        _synchronize(device)
        start = time.perf_counter()
        diffusion_image = None
        diffusion_error = ""
        try:
            diffusion_image = diffusion_inpainter(
                batch,
                [mask],
                args.prompt,
                negative_prompt=args.negative_prompt,
                num_inference_steps=args.inference_steps,
                guidance_scale=args.guidance_scale,
            )["image"][0]
        except RuntimeError as exc:
            if "Diffusion safety checker flagged" not in str(exc):
                raise
            diffusion_error = str(exc)
            print(f"[{index}/{len(samples)}] {relative_name}: {diffusion_error}")
        _synchronize(device)
        diffusion_elapsed = time.perf_counter() - start

        relative_path = Path(relative_name.replace("/", "\\"))
        telea_path = (telea_dir / relative_path).with_suffix(".png")
        telea_path.parent.mkdir(parents=True, exist_ok=True)
        telea_image.save(telea_path)
        if diffusion_image is not None:
            diffusion_path = (diffusion_dir / relative_path).with_suffix(".png")
            diffusion_path.parent.mkdir(parents=True, exist_ok=True)
            diffusion_image.save(diffusion_path)

        images_to_classify = [original, telea_image]
        if diffusion_image is not None:
            images_to_classify.append(diffusion_image)
        predictions = classify(
            classifier,
            preprocess,
            images_to_classify,
            class_labels,
        )
        baseline, telea_prediction = predictions[:2]
        diffusion_prediction = predictions[2] if diffusion_image is not None else None
        if target is not None:
            all_targets.append(target)
        baseline_predictions.append(baseline)
        telea_predictions.append(telea_prediction)
        if diffusion_prediction is not None:
            diffusion_predictions.append(diffusion_prediction)
            successful_diffusion_seconds.append(diffusion_elapsed)
            if target is not None:
                diffusion_targets.append(target)
        telea_seconds.append(telea_elapsed)
        diffusion_seconds.append(diffusion_elapsed)

        rows.append(
            {
                "image": relative_name,
                "_source_path": str(image_path),
                "target_class": "" if target is None else target,
                "original_top1": baseline["top1"],
                "original_top1_label": baseline["top1_label"],
                "original_top1_confidence": baseline["top1_confidence"],
                "telea_top1": telea_prediction["top1"],
                "telea_top1_label": telea_prediction["top1_label"],
                "telea_top1_confidence": telea_prediction["top1_confidence"],
                "telea_top1_correct": (
                    "" if target is None else int(telea_prediction["top1"] == target)
                ),
                "telea_top5_correct": (
                    "" if target is None else int(target in telea_prediction["top5"])
                ),
                "telea_matches_original": int(
                    telea_prediction["top1"] == baseline["top1"]
                ),
                "telea_seconds": telea_elapsed,
                "diffusion_top1": (
                    "" if diffusion_prediction is None else diffusion_prediction["top1"]
                ),
                "diffusion_top1_label": (
                    "" if diffusion_prediction is None else diffusion_prediction["top1_label"]
                ),
                "diffusion_top1_confidence": (
                    ""
                    if diffusion_prediction is None
                    else diffusion_prediction["top1_confidence"]
                ),
                "diffusion_top1_correct": (
                    ""
                    if target is None or diffusion_prediction is None
                    else int(diffusion_prediction["top1"] == target)
                ),
                "diffusion_top5_correct": (
                    ""
                    if target is None or diffusion_prediction is None
                    else int(target in diffusion_prediction["top5"])
                ),
                "diffusion_matches_original": (
                    ""
                    if diffusion_prediction is None
                    else int(diffusion_prediction["top1"] == baseline["top1"])
                ),
                "diffusion_seconds": diffusion_elapsed,
                "diffusion_error": diffusion_error,
            }
        )
        print(
            f"[{index}/{len(samples)}] {relative_name}: "
            f"Telea {telea_elapsed:.2f}s, "
            f"diffusion {diffusion_elapsed:.2f}s"
            + (" (safety-blocked)" if diffusion_error else "")
        )

    summary = {
        "dataset": (
            "Places365 labeled validation list"
            if args.source == "places365"
            else "local Diffusion/test-data original photos (unlabeled)"
            if args.source == "test-data"
            else "JeffL2019/D2KPoseDataset InstaPose photos (unlabeled)"
        ),
        "images": len(samples),
        "diffusion_successful_images": len(diffusion_predictions),
        "diffusion_safety_checker_failures": sum(
            bool(row["diffusion_error"]) for row in rows
        ),
        "paired_successful_comparison_images": len(diffusion_predictions),
        "device": device,
        "places365_classifier_device": device,
        "places365_ground_truth_accuracy_available": bool(all_targets),
        "places365_top1_accuracy": (
            {
                "original": _accuracy(baseline_predictions, all_targets, 1),
                "telea": _accuracy(telea_predictions, all_targets, 1),
                "diffusion": (
                    _accuracy(diffusion_predictions, diffusion_targets, 1)
                    if diffusion_predictions
                    else None
                ),
            }
            if all_targets
            else None
        ),
        "places365_top5_accuracy": (
            {
                "original": _accuracy(baseline_predictions, all_targets, 5),
                "telea": _accuracy(telea_predictions, all_targets, 5),
                "diffusion": (
                    _accuracy(diffusion_predictions, diffusion_targets, 5)
                    if diffusion_predictions
                    else None
                ),
            }
            if all_targets
            else None
        ),
        "top1_scene_agreement_with_original": {
            "telea": sum(
                result["top1"] == original["top1"]
                for result, original in zip(
                    telea_predictions, baseline_predictions, strict=True
                )
            )
            / len(samples),
            "diffusion": (
                sum(
                    row["diffusion_matches_original"] == 1
                    for row in rows
                    if row["diffusion_matches_original"] != ""
                )
                / len(diffusion_predictions)
                if diffusion_predictions
                else None
            ),
        },
        "paired_top1_scene_agreement_with_original": {
            "telea": (
                sum(
                    row["telea_matches_original"] == 1
                    for row in rows
                    if row["diffusion_matches_original"] != ""
                )
                / len(diffusion_predictions)
                if diffusion_predictions
                else None
            ),
            "diffusion": (
                sum(
                    row["diffusion_matches_original"] == 1
                    for row in rows
                    if row["diffusion_matches_original"] != ""
                )
                / len(diffusion_predictions)
                if diffusion_predictions
                else None
            ),
        },
        "mean_top1_confidence": {
            "original": _mean(
                [prediction["top1_confidence"] for prediction in baseline_predictions]
            ),
            "telea": _mean(
                [prediction["top1_confidence"] for prediction in telea_predictions]
            ),
            "diffusion": (
                _mean(
                    [
                        prediction["top1_confidence"]
                        for prediction in diffusion_predictions
                    ]
                )
                if diffusion_predictions
                else None
            ),
        },
        "paired_mean_top1_confidence": {
            "original": (
                _mean(
                    [
                        baseline_predictions[index]["top1_confidence"]
                        for index, row in enumerate(rows)
                        if row["diffusion_matches_original"] != ""
                    ]
                )
                if diffusion_predictions
                else None
            ),
            "telea": (
                _mean(
                    [
                        telea_predictions[index]["top1_confidence"]
                        for index, row in enumerate(rows)
                        if row["diffusion_matches_original"] != ""
                    ]
                )
                if diffusion_predictions
                else None
            ),
            "diffusion": (
                _mean(
                    [
                        prediction["top1_confidence"]
                        for prediction in diffusion_predictions
                    ]
                )
                if diffusion_predictions
                else None
            ),
        },
        "mean_inpainting_seconds_per_image": {
            "telea": _mean(telea_seconds),
            "diffusion": _mean(diffusion_seconds),
        },
        "mean_successful_diffusion_seconds_per_image": (
            _mean(successful_diffusion_seconds)
            if successful_diffusion_seconds
            else None
        ),
        "settings": {
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "inference_steps": args.inference_steps,
            "guidance_scale": args.guidance_scale,
            "telea_radius": args.radius,
            "mask_dilation": args.dilation,
            "seed": args.seed,
        },
    }

    with (output_root / "results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        csv_rows = [
            {
                key: value
                for key, value in row.items()
                if not key.startswith("_")
            }
            for row in rows
        ]
        writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    save_comparison_sheets(rows, output_root)
    print(json.dumps(summary, indent=2))
    print(f"Saved per-image results and inpainted images to {output_root}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Telea and Stable Diffusion inpainting using Places365 "
            "scene classification."
        )
    )
    parser.add_argument(
        "--source",
        choices=("places365", "test-data", "huggingface"),
        default="test-data",
        help=(
            "Use Places365 validation images, local test photos, "
            "or InstaPose Hugging Face photos."
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "Diffusion" / "test-data",
        help=(
            "Image root for source=places365 or test-data "
            "(default: Diffusion/test-data)."
        ),
    )
    parser.add_argument(
        "--labels",
        type=Path,
        help="Places365 validation list with relative image path and class index (required for source=places365).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("places365_inpainting_benchmark"),
        help="Output directory for images, results.csv, and summary.json.",
    )
    parser.add_argument(
        "--limit",         type=int, default=10, help="Maximum number of images to benchmark (default: 10)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Subset sampling seed.")
    parser.add_argument("--device", help="Inference device, e.g. cuda or cpu.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--inference-steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--radius", type=float, default=3.0, help="Telea radius.")
    parser.add_argument(
        "--dilation",
        type=int,
        default=7,
        help="Odd person-mask dilation kernel size; 0 disables dilation.",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.source == "places365" and args.labels is None:
        parser.error("--labels is required for --source places365.")
    if args.source == "huggingface" and args.limit < 1:
        parser.error("--limit must be at least 1 for --source huggingface.")
    if args.inference_steps < 1:
        parser.error("--inference-steps must be at least 1.")
    if args.radius <= 0:
        parser.error("--radius must be positive.")
    if args.dilation < 0 or (args.dilation > 0 and args.dilation % 2 == 0):
        parser.error("--dilation must be 0 or a positive odd integer.")
    if args.guidance_scale < 0:
        parser.error("--guidance-scale must not be negative.")
    run_benchmark(args)


if __name__ == "__main__":
    main()
