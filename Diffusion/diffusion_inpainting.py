"""Stable Diffusion inpainting for InstaPose batches."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import torch
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image, ImageFilter

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"


class InpaintingBatch(TypedDict):
    """InstaPose-shaped batch with generated RGB images."""

    image: list[Image.Image]
    name: list[str]
    part: list[str]


class DiffusionInpainter:
    """Inpaint masked image regions using Stable Diffusion.

    The pipeline is loaded once and reused across calls. Mask pixels greater
    than zero are inpainted; zero-valued pixels are preserved from the source.
    """

    def __init__(self, model_id: str = MODEL_ID, device: str | None = None) -> None:
        """Load the inpainting model.

        Args:
            model_id: Hugging Face model ID for a compatible inpainting model.
            device: Inference device. Defaults to CUDA when available, else CPU.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.pipeline = (
            StableDiffusionInpaintPipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
            )
            .to(self.device)
        )

    def __call__(
        self,
        batch: InpaintingBatch,
        masks: list[Image.Image | np.ndarray],
        prompt: str,
        *,
        negative_prompt: str | None = None,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        strength: float = 0.85,
        mask_dilation: int = 8,
        max_dimension: int = 768,
        seed: int | None = None,
    ) -> InpaintingBatch:
        """Inpaint each image and preserve the input batch metadata.

        Args:
            batch: InstaPose batch with aligned image, name, and part lists.
            masks: One grayscale PIL mask or 2D NumPy array per photo.
                The person is 255/nonzero and background is 0.
            prompt: Description of the background to generate in masked areas.
            negative_prompt: Optional description of content to avoid.
            num_inference_steps: Number of diffusion denoising steps.
            guidance_scale: Strength of text-prompt guidance.
            strength: How strongly to regenerate the masked region.
            mask_dilation: Extra mask border in pixels. Set to zero to disable.
            max_dimension: Maximum inference width or height.
            seed: Optional seed for reproducible output.

        Returns:
            A batch dict with exactly image, name, and part lists.
            Images are RGB and preserve each source photo's dimensions.
        """
        if not isinstance(batch, dict):
            raise TypeError(f"batch must be a dict. Got {type(batch).__name__}.")
        if set(batch) != {"image", "name", "part"}:
            raise ValueError("batch must contain exactly the image, name, and part keys.")
        images = batch["image"]
        names = batch["name"]
        parts = batch["part"]
        if (
            not isinstance(images, list)
            or not isinstance(names, list)
            or not isinstance(parts, list)
        ):
            raise TypeError("batch image, name, and part values must be lists.")
        if not isinstance(masks, list):
            raise TypeError(f"masks must be a list. Got {type(masks).__name__}.")
        if len(images) != len(names) or len(images) != len(parts) or len(images) != len(masks):
            raise ValueError(
                "batch image, name, part, and masks lists must have the same length."
            )
        if any(not isinstance(name, str) for name in names):
            raise TypeError("every batch name must be a string.")
        if any(not isinstance(part, str) for part in parts):
            raise TypeError("every batch part must be a string.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be at least 1.")
        if not 0 < strength <= 1:
            raise ValueError("strength must be greater than 0 and at most 1.")
        if mask_dilation < 0:
            raise ValueError("mask_dilation must be non-negative.")
        if max_dimension < 64:
            raise ValueError("max_dimension must be at least 64.")

        return {
            "image": [
                self._inpaint_image(
                    image,
                    mask,
                    prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    strength=strength,
                    mask_dilation=mask_dilation,
                    max_dimension=max_dimension,
                    seed=None if seed is None else seed + index,
                )
                for index, (image, mask) in enumerate(
                    zip(images, masks, strict=True)
                )
            ],
            "name": list(names),
            "part": list(parts),
        }

    def _inpaint_image(
        self,
        image: Image.Image,
        mask: Image.Image | np.ndarray,
        prompt: str,
        *,
        negative_prompt: str | None,
        num_inference_steps: int,
        guidance_scale: float,
        strength: float,
        mask_dilation: int,
        max_dimension: int,
        seed: int | None,
    ) -> Image.Image:
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"every batch image must be a PIL Image. Got {type(image).__name__}."
            )
        source = image.convert("RGB")
        if isinstance(mask, Image.Image):
            mask_array = np.asarray(mask.convert("L"))
        elif isinstance(mask, np.ndarray):
            if mask.ndim != 2:
                raise ValueError(f"mask array must be 2D. Got shape {mask.shape}.")
            mask_array = mask
        else:
            raise TypeError(
                f"mask must be a PIL Image or 2D NumPy array. Got {type(mask).__name__}."
            )

        if mask_array.shape != (source.height, source.width):
            raise ValueError(
                "mask dimensions must match image dimensions. "
                f"Got mask {mask_array.shape[::-1]} and image "
                f"{(source.width, source.height)}."
            )
        if not (
            np.issubdtype(mask_array.dtype, np.number)
            or mask_array.dtype == np.bool_
        ):
            raise TypeError(
                f"mask must contain numeric or boolean values. Got {mask_array.dtype}."
            )

        binary_mask = np.where(mask_array > 0, 255, 0).astype(np.uint8)
        if not binary_mask.any():
            return source

        mask_padding = mask_dilation
        inpaint_mask = np.asarray(
            Image.fromarray(binary_mask).filter(ImageFilter.MaxFilter(mask_padding * 2 + 1))
            if mask_padding
            else binary_mask
        )

        original_width, original_height = source.size
        padded_width = (original_width + 7) // 8 * 8
        padded_height = (original_height + 7) // 8 * 8
        image_array = np.pad(
            np.asarray(source),
            (
                (0, padded_height - original_height),
                (0, padded_width - original_width),
                (0, 0),
            ),
            mode="edge",
        )
        padded_mask = np.pad(
            inpaint_mask,
            ((0, padded_height - original_height), (0, padded_width - original_width)),
            mode="constant",
            constant_values=0,
        )

        # SD 1.5 was trained at 512px; scale smaller photos for inference only.
        scale = max(1.0, 512 / min(padded_width, padded_height))
        scale = min(scale, max_dimension / max(padded_width, padded_height))
        inference_width = int(np.ceil(padded_width * scale / 8) * 8)
        inference_height = int(np.ceil(padded_height * scale / 8) * 8)
        inference_image = Image.fromarray(image_array).resize(
            (inference_width, inference_height),
            Image.Resampling.LANCZOS,
        )
        inference_mask = Image.fromarray(padded_mask).resize(
            (inference_width, inference_height),
            Image.Resampling.NEAREST,
        )

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        pipeline_result = self.pipeline(
            prompt=prompt,
            image=inference_image,
            mask_image=inference_mask,
            width=inference_width,
            height=inference_height,
            padding_mask_crop=64,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            strength=strength,
            generator=generator,
        )
        if (
            pipeline_result.nsfw_content_detected
            and pipeline_result.nsfw_content_detected[0]
        ):
            raise RuntimeError(
                "Diffusion safety checker flagged the generated image; "
                "no inpainted image was returned."
            )

        generated = pipeline_result.images[0].convert("RGB")
        if generated.size != (padded_width, padded_height):
            generated = generated.resize(
                (padded_width, padded_height),
                Image.Resampling.LANCZOS,
            )
        generated_array = np.asarray(
            generated.crop((0, 0, original_width, original_height))
        )
        original_array = np.asarray(source)
        alpha = np.asarray(
            Image.fromarray(inpaint_mask).filter(
                ImageFilter.GaussianBlur(radius=max(1, mask_padding / 2))
            ),
            dtype=np.float32,
        ) / 255
        composited = (
            generated_array.astype(np.float32) * alpha[:, :, None]
            + original_array.astype(np.float32) * (1 - alpha[:, :, None])
        )
        return Image.fromarray(np.clip(np.rint(composited), 0, 255).astype(np.uint8))
