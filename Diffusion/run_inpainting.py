"""Inpaint the detected person in one photo from the command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "temp-inbox"))

from diffusion_inpainting import DiffusionInpainter
from person_mask_mask2former import Mask2FormerPersonMasker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove the detected person using Stable Diffusion inpainting."
    )
    parser.add_argument("image", type=Path, help="Path to the source image.")
    parser.add_argument(
        "prompt",
        help="Description of the background to generate in the masked area.",
    )
    parser.add_argument(
        "--negative-prompt",
        help="Optional description of content to avoid in the generated fill.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output image path (defaults to <image>_inpainted.png).",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"image file does not exist: {args.image}")

    output_path = args.output or args.image.with_name(
        f"{args.image.stem}_inpainted.png"
    )

    with Image.open(args.image) as source:
        image = source.convert("RGB")

    print("Loading person-mask model...")
    person_masks = Mask2FormerPersonMasker()([image])
    if not person_masks[0].any():
        raise RuntimeError(f"No person was detected in {args.image}.")

    print("Loading Stable Diffusion inpainting model...")
    inpainter = DiffusionInpainter()
    batch = {
        "image": [image],
        "name": [args.image.name],
        "part": [args.image.parent.name],
    }
    result = inpainter(
        batch,
        person_masks,
        args.prompt,
        negative_prompt=args.negative_prompt,
    )
    result["image"][0].save(output_path)
    print(f"Saved inpainted image to {output_path}")


if __name__ == "__main__":
    main()
