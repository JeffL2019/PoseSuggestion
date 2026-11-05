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

From a fresh checkout, install the runtime dependencies into a virtual
environment from PowerShell. Install PyTorch separately using the command
generated for your operating system and CUDA version at
<https://pytorch.org/get-started/locally/>:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For a CPU-only Windows install, the PyTorch step is:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

The scripts use only repository-relative imports and download model weights
from Hugging Face into the user's normal cache on first run. No project-local
model paths, absolute paths, or machine-specific configuration are required.

Example using the existing Mask2Former person-mask method:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))
sys.path.insert(0, str(Path("experimentation/diffusion").resolve()))
from person_mask_mask2former import Mask2FormerPersonMasker
from diffusion_inpainting import DiffusionInpainter

batch = ...  # InstaPose batch dict from instapose_zip_loader()
person_masks = Mask2FormerPersonMasker()(batch["image"])
inpainter = DiffusionInpainter()
inpainted_batch = inpainter(
    batch,
    person_masks,
    "a plain light gray wall and floor with soft natural shadows",
    negative_prompt="person, people, human, body, face, clothing, figure",
    strength=0.85,
    mask_dilation=8,
    max_dimension=768,
    seed=1234,
)
# inpainted_batch has image, name, and part lists aligned by index.
```

### Run from PowerShell

Run the script with a photo and a prompt describing the background to generate:

```powershell
.\.venv\Scripts\python.exe experimentation\diffusion\run_inpainting.py "C:\path\to\photo.jpg" "an empty beach with gentle waves"
```

An optional negative prompt can discourage content such as a regenerated person:

```powershell
.\.venv\Scripts\python.exe experimentation\diffusion\run_inpainting.py "C:\path\to\photo.jpg" "an empty room with a plain wall" --negative-prompt "person, people, human, body, clothing, face"
```

Quality and reproducibility controls are available on the command line:

```powershell
.\.venv\Scripts\python.exe experimentation\diffusion\run_inpainting.py "C:\path\to\photo.jpg" "a realistic empty room with a pale gray wall and wooden floor, matching the original perspective and soft natural lighting" --negative-prompt "person, people, human, face, body, limbs, clothing, mannequin, duplicate objects, artifacts" --strength 0.85 --mask-dilation 8 --steps 30 --seed 1234
```

Use `--mask-dilation 0` when the generated region is too large, lower
`--max-dimension` to `512` for limited VRAM, and use a different seed to
generate another candidate. The same seed and settings reproduce the same
result on the same PyTorch/device configuration.

Specify `--output` to choose another output path:

```powershell
.\.venv\Scripts\python.exe experimentation\diffusion\run_inpainting.py "C:\path\to\photo.jpg" "a quiet garden" --output "C:\path\to\result.png"
```

The first run downloads the model weights from Hugging Face. CUDA is used
automatically when available; CPU inference is supported but slower. If the
safety checker flags a generated image, the inpainting call raises an error
instead of returning the checker’s black placeholder.

The repository does not include sample photos or generated test images. Use
your own image path with the command-line example above. The input image is
not modified; output is written to the path supplied with `--output`.
