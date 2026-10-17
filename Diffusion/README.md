# Diffusion Inpainting

Diffusion-based image generation tools for the PoseSuggestion project.

## Inpainting

`diffusion_inpainting.py` provides `DiffusionInpainter`, which accepts an
InstaPose batch (`image`, `name`, and `part` lists), one grayscale person mask
per image, and a text prompt shared by the batch. Masks use 255/nonzero for the
person and 0 for the background. It returns the same three-key batch shape,
with RGB PIL images in `image`; names, shard parts, ordering, and each photo's
original dimensions are preserved. Small inputs are temporarily enlarged for
Stable Diffusion 1.5 inference and restored to their original dimensions.

This uses Stable Diffusion neural inpainting. It is not LaMa and does not use
Telea or fast marching. Because the hidden background must be generated, results
can contain artifacts or invented details.

From the repository root, install the runtime dependencies into a virtual
environment from PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Diffusion\requirements.txt
```

Example using the existing Mask2Former person-mask method:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("temp-inbox").resolve()))
from person_mask_mask2former import Mask2FormerPersonMasker
from Diffusion.diffusion_inpainting import DiffusionInpainter

batch = ...  # InstaPose batch dict from instapose_zip_loader()
person_masks = Mask2FormerPersonMasker()(batch["image"])
inpainter = DiffusionInpainter()
inpainted_batch = inpainter(
    batch,
    person_masks,
    "a plain light gray wall and floor with soft natural shadows",
    negative_prompt="person, people, human, body, face, clothing, figure",
)
# inpainted_batch has image, name, and part lists aligned by index.
```

### Run from PowerShell

Run the script with a photo and a prompt describing the background to generate:

```powershell
.\.venv\Scripts\python.exe Diffusion\run_inpainting.py "C:\path\to\photo.jpg" "an empty beach with gentle waves"
```

An optional negative prompt can discourage content such as a regenerated person:

```powershell
.\.venv\Scripts\python.exe Diffusion\run_inpainting.py "C:\path\to\photo.jpg" "an empty room with a plain wall" --negative-prompt "person, people, human, body, clothing, face"
```

Specify `--output` to choose another output path:

```powershell
.\.venv\Scripts\python.exe Diffusion\run_inpainting.py "C:\path\to\photo.jpg" "a quiet garden" --output "C:\path\to\result.png"
```

To rerun the Hugging Face sample test from this project:

```powershell
.\.venv\Scripts\python.exe Diffusion\run_inpainting.py "Diffusion\test-data\huggingface_sample.jpg" "plain uninterrupted light gray wall and floor with soft natural shadows" --negative-prompt "person, people, human, body, face, clothing, figure, silhouette, extra balloon, duplicate balloon, pole, stick, objects" --output "Diffusion\test-data\huggingface_inpainted.png"
```

The sample photo is from the public
[JeffL2019/D2KPoseDataset](https://huggingface.co/datasets/JeffL2019/D2KPoseDataset).
The sample input, detected person mask, and generated result are kept in
`Diffusion/test-data/` for inspection.

The first run downloads the model weights from Hugging Face. CUDA is used
automatically when available; CPU inference is supported but slower. If the
safety checker flags a generated image, the inpainting call raises an error
instead of returning the checker’s black placeholder.
