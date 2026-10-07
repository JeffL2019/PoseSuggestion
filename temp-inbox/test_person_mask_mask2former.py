"""Tests for the Mask2Former person masker that never load the model.

Mask2Former Swin-L is mocked at the Hugging Face boundary. Image fixtures
come from the local datasets root. InstaPose is stored there as
instapose_img_247k_part_* folders. Set DSCI535_DATASETS to move the root,
or INSTAPOSE_IMAGE_DIR to point at one image folder.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))


def _ensure_transformers_importable() -> None:
    """Satisfy the masker's import without installing transformers."""
    try:
        import transformers  # noqa: F401
    except ImportError:
        fake = types.ModuleType("transformers")
        fake.AutoImageProcessor = MagicMock(name="AutoImageProcessor")
        fake.Mask2FormerForUniversalSegmentation = MagicMock(
            name="Mask2FormerForUniversalSegmentation"
        )
        sys.modules["transformers"] = fake


_ensure_transformers_importable()

import person_mask_mask2former as person_mask  # noqa: E402

_DATASETS_ROOT = Path(
    r"C:\Users\jesse_ccn\Documents\Rice University\DSCI 535\Datasets"
)
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def _datasets_root() -> Path:
    """Return the local course datasets directory."""
    raw = os.environ.get("DSCI535_DATASETS")
    return Path(raw) if raw else _DATASETS_ROOT


def _instapose_dir() -> Path | None:
    """Return one local InstaPose image directory, if any part is on disk."""
    override = os.environ.get("INSTAPOSE_IMAGE_DIR")
    if override:
        path = Path(override)
        return path if _first_images(path, count=1) else None
    root = _datasets_root()
    if _first_images(root, count=1):
        return root
    if not root.is_dir():
        return None
    for child in sorted(path for path in root.iterdir() if path.is_dir()):
        if _first_images(child, count=1):
            return child
    return None


def _first_images(directory: Path, count: int) -> list[Path]:
    if not directory.is_dir():
        return []
    found: list[Path] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.lower().endswith(_IMAGE_SUFFIXES):
                found.append(Path(entry.path))
                if len(found) == count:
                    break
    return found


def _load_masker(
    id2label: dict[str, str] | None = None,
    device: str = "cpu",
    threshold: float = person_mask.THRESHOLD,
) -> tuple[person_mask.Mask2FormerPersonMasker, MagicMock, MagicMock]:
    """Build a masker whose weights are stand-ins, not Swin-L."""
    labels = {"0": "person", "1": "bicycle"} if id2label is None else id2label
    processor = MagicMock(name="processor")
    model = MagicMock(name="model")
    model.config.id2label = labels
    model.to.return_value = model
    model.eval.return_value = model
    processor.return_value.to.return_value = {"pixel_values": torch.zeros(1)}

    with (
        patch.object(
            person_mask.AutoImageProcessor,
            "from_pretrained",
            return_value=processor,
        ) as load_processor,
        patch.object(
            person_mask.Mask2FormerForUniversalSegmentation,
            "from_pretrained",
            return_value=model,
        ) as load_model,
    ):
        masker = person_mask.Mask2FormerPersonMasker(
            threshold=threshold,
            device=device,
        )

    load_processor.assert_called_once_with(person_mask.MODEL_ID)
    load_model.assert_called_once_with(person_mask.MODEL_ID)
    model.to.assert_called_once_with(device)
    model.eval.assert_called_once_with()
    return masker, processor, model


def _empty_results(count: int) -> list[dict[str, object]]:
    return [{"segmentation": None, "segments_info": []} for _ in range(count)]


def test_only_person_instances_are_painted() -> None:
    """Person ids become 255. Other COCO classes stay 0."""
    masker, processor, model = _load_masker()
    image = Image.new("RGB", (4, 4), (1, 2, 3))
    segmentation = torch.tensor(
        [
            [0, 1, 1, 2],
            [0, 1, 1, 2],
            [3, 3, 0, 0],
            [3, 3, 0, 0],
        ]
    )
    processor.post_process_instance_segmentation.return_value = [
        {
            "segmentation": segmentation,
            "segments_info": [
                {"id": 1, "label_id": 0, "score": 0.91},
                {"id": 2, "label_id": 1, "score": 0.88},
                {"id": 3, "label_id": 0, "score": 0.62},
            ],
        }
    ]

    masks = masker([image])

    expected = np.array(
        [
            [0, 255, 255, 0],
            [0, 255, 255, 0],
            [255, 255, 0, 0],
            [255, 255, 0, 0],
        ],
        dtype=np.uint8,
    )
    assert len(masks) == 1
    np.testing.assert_array_equal(masks[0], expected)
    assert model.call_count == 1
    postprocess = processor.post_process_instance_segmentation
    postprocess.assert_called_once_with(
        model.return_value,
        target_sizes=[(4, 4)],
        threshold=person_mask.THRESHOLD,
    )


def test_image_with_no_person_is_an_empty_mask() -> None:
    """A missing person, or only non-person instances, yields zeros."""
    masker, processor, _model = _load_masker()
    images = [
        Image.new("RGB", (5, 3), (8, 8, 8)),
        Image.new("RGB", (5, 3), (9, 9, 9)),
    ]
    processor.post_process_instance_segmentation.return_value = [
        {"segmentation": None, "segments_info": []},
        {
            "segmentation": torch.ones((3, 5), dtype=torch.int64),
            "segments_info": [{"id": 1, "label_id": 1, "score": 0.99}],
        },
    ]

    masks = masker(images)

    assert [mask.shape for mask in masks] == [(3, 5), (3, 5)]
    assert all(mask.dtype == np.uint8 for mask in masks)
    np.testing.assert_array_equal(masks[0], np.zeros((3, 5), dtype=np.uint8))
    np.testing.assert_array_equal(masks[1], np.zeros((3, 5), dtype=np.uint8))


def test_default_threshold_is_forwarded() -> None:
    masker, processor, _model = _load_masker(threshold=0.35)
    image = Image.new("RGB", (6, 2), (4, 5, 6))
    processor.post_process_instance_segmentation.return_value = _empty_results(1)

    masks = masker([image])

    assert masks[0].shape == (2, 6)
    processor.post_process_instance_segmentation.assert_called_once_with(
        masker.model.return_value,
        target_sizes=[(2, 6)],
        threshold=0.35,
    )


@pytest.mark.parametrize("override", [0.8, 0.0])
def test_threshold_override_reaches_postprocess(override: float) -> None:
    """An explicit cutoff, including zero, replaces the instance default."""
    masker, processor, _model = _load_masker(threshold=0.35)
    image = Image.new("RGB", (6, 2), (4, 5, 6))
    processor.post_process_instance_segmentation.return_value = _empty_results(1)

    masker([image], threshold=override)

    assert (
        processor.post_process_instance_segmentation.call_args.kwargs["threshold"]
        == override
    )


def test_requested_device_is_forwarded() -> None:
    masker, _processor, model = _load_masker(device="cuda")

    assert masker.device == "cuda"
    model.to.assert_called_once_with("cuda")


def test_cpu_is_used_when_cuda_is_unavailable() -> None:
    processor = MagicMock(name="processor")
    model = MagicMock(name="model")
    model.config.id2label = {"0": "person"}
    model.to.return_value = model
    model.eval.return_value = model

    with (
        patch.object(person_mask.torch.cuda, "is_available", return_value=False),
        patch.object(
            person_mask.AutoImageProcessor,
            "from_pretrained",
            return_value=processor,
        ),
        patch.object(
            person_mask.Mask2FormerForUniversalSegmentation,
            "from_pretrained",
            return_value=model,
        ),
    ):
        masker = person_mask.Mask2FormerPersonMasker()

    assert masker.device == "cpu"
    model.to.assert_called_once_with("cpu")


def test_uint8_numpy_batch_reaches_the_processor() -> None:
    masker, processor, _model = _load_masker()
    frame = np.zeros((5, 7, 3), dtype=np.uint8)
    frame[:, :, 0] = 10
    frame[:, :, 1] = 20
    frame[:, :, 2] = 30
    processor.post_process_instance_segmentation.return_value = _empty_results(2)

    masks = masker([frame, frame])

    assert [mask.shape for mask in masks] == [(5, 7), (5, 7)]
    sent = processor.call_args.kwargs["images"]
    assert processor.call_args.kwargs["return_tensors"] == "pt"
    assert len(sent) == 2
    assert all(image.mode == "RGB" and image.size == (7, 5) for image in sent)
    np.testing.assert_array_equal(np.asarray(sent[0]), frame)


def test_single_numpy_image_is_wrapped_as_a_batch() -> None:
    masker, processor, _model = _load_masker()
    frame = np.zeros((4, 3, 3), dtype=np.uint8)
    processor.post_process_instance_segmentation.return_value = _empty_results(1)

    masks = masker(frame)

    assert masks[0].shape == (4, 3)
    sent = processor.call_args.kwargs["images"]
    assert len(sent) == 1
    np.testing.assert_array_equal(np.asarray(sent[0]), frame)


def test_float_tensor_is_scaled_to_rgb() -> None:
    """Channel-first float tensors in [0, 1] become uint8 RGB images."""
    masker, processor, _model = _load_masker()
    frame = torch.full((1, 3, 4, 6), 0.25, requires_grad=True)
    processor.post_process_instance_segmentation.return_value = _empty_results(1)

    masks = masker(frame)

    assert masks[0].shape == (4, 6)
    sent = processor.call_args.kwargs["images"][0]
    assert sent.mode == "RGB"
    assert sent.size == (6, 4)
    expected = np.full((4, 6, 3), np.uint8(0.25 * 255), dtype=np.uint8)
    np.testing.assert_array_equal(np.asarray(sent), expected)


def test_single_chw_tensor_is_batched() -> None:
    masker, processor, _model = _load_masker()
    frame = torch.zeros((3, 4, 6))
    frame[0] = 1
    processor.post_process_instance_segmentation.return_value = _empty_results(1)

    masks = masker(frame)

    assert masks[0].shape == (4, 6)
    pixels = np.asarray(processor.call_args.kwargs["images"][0])
    assert pixels.shape == (4, 6, 3)
    assert int(pixels[:, :, 0].min()) == 255
    assert int(pixels[:, :, 1].max()) == 0


def test_grayscale_pil_is_converted_to_rgb() -> None:
    masker, processor, _model = _load_masker()
    image = Image.new("L", (6, 4), 40)
    processor.post_process_instance_segmentation.return_value = _empty_results(1)

    masks = masker([image])

    assert masks[0].shape == (4, 6)
    sent = processor.call_args.kwargs["images"][0]
    assert sent.mode == "RGB"
    assert sent.size == (6, 4)
    np.testing.assert_array_equal(np.asarray(sent)[:, :, 0], np.full((4, 6), 40))


def test_missing_person_label_raises() -> None:
    processor = MagicMock(name="processor")
    model = MagicMock(name="model")
    model.config.id2label = {"1": "bicycle"}
    model.to.return_value = model
    model.eval.return_value = model

    with (
        patch.object(
            person_mask.AutoImageProcessor,
            "from_pretrained",
            return_value=processor,
        ),
        patch.object(
            person_mask.Mask2FormerForUniversalSegmentation,
            "from_pretrained",
            return_value=model,
        ),
        pytest.raises(StopIteration),
    ):
        person_mask.Mask2FormerPersonMasker(device="cpu")


def test_mixed_sizes_keep_one_forward_and_separate_masks() -> None:
    """Different photo sizes stay one model call and return one mask each."""
    masker, processor, model = _load_masker()
    wide = Image.new("RGB", (6, 2), (1, 1, 1))
    tall = Image.new("RGB", (3, 5), (2, 2, 2))
    wide_instances = torch.zeros((2, 6), dtype=torch.int64)
    wide_instances[:, 1:3] = 1
    tall_instances = torch.zeros((5, 3), dtype=torch.int64)
    tall_instances[0:2, :] = 4
    processor.post_process_instance_segmentation.return_value = [
        {
            "segmentation": wide_instances,
            "segments_info": [{"id": 1, "label_id": 0, "score": 0.9}],
        },
        {
            "segmentation": tall_instances,
            "segments_info": [{"id": 4, "label_id": 0, "score": 0.8}],
        },
    ]

    masks = masker([wide, tall])

    assert model.call_count == 1
    assert [mask.shape for mask in masks] == [(2, 6), (5, 3)]
    assert int(masks[0][:, 1:3].min()) == 255
    assert int(masks[0][:, 0].max()) == 0
    assert int(masks[1][0:2].min()) == 255
    assert int(masks[1][2:].max()) == 0
    processor.post_process_instance_segmentation.assert_called_once_with(
        model.return_value,
        target_sizes=[(2, 6), (5, 3)],
        threshold=person_mask.THRESHOLD,
    )


def test_local_instapose_images_keep_their_spatial_size() -> None:
    """Real dataset images pass through. The segmenter stays mocked."""
    directory = _instapose_dir()
    if directory is None:
        pytest.skip(
            "No local InstaPose images under "
            f"{_datasets_root()}. Set DSCI535_DATASETS or INSTAPOSE_IMAGE_DIR."
        )
    paths = _first_images(directory, count=2)
    if len(paths) < 2:
        pytest.skip("Need at least two images in the InstaPose directory.")

    opened = [Image.open(path).convert("RGB") for path in paths]
    masker, processor, _model = _load_masker()
    width, height = opened[0].size
    top, bottom = height // 4, max(height // 4 + 1, (height * 3) // 4)
    left, right = width // 4, max(width // 4 + 1, (width * 3) // 4)
    segmentation = torch.zeros((height, width), dtype=torch.int64)
    segmentation[top:bottom, left:right] = 1
    processor.post_process_instance_segmentation.return_value = [
        {
            "segmentation": segmentation,
            "segments_info": [{"id": 1, "label_id": 0, "score": 0.95}],
        },
        {"segmentation": None, "segments_info": []},
    ]

    masks = masker(opened)

    assert [mask.shape for mask in masks] == [
        (image.height, image.width) for image in opened
    ]
    assert all(mask.dtype == np.uint8 for mask in masks)
    assert int(masks[1].max()) == 0
    sent = processor.call_args.kwargs["images"]
    assert [image.size for image in sent] == [image.size for image in opened]
    processor.post_process_instance_segmentation.assert_called_once_with(
        masker.model.return_value,
        target_sizes=[(image.height, image.width) for image in opened],
        threshold=person_mask.THRESHOLD,
    )
    np.testing.assert_array_equal(np.asarray(sent[0]), np.asarray(opened[0]))
    np.testing.assert_array_equal(
        masks[0][top:bottom, left:right],
        np.full((bottom - top, right - left), 255, dtype=np.uint8),
    )
