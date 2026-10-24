# Places365 Inpainting Benchmark

This benchmark compares Telea and Stable Diffusion inpainting on the same
images and automatically generated person masks, then evaluates the results
with a Places365 scene classifier. It reports:

- Places365 Top-1 and Top-5 accuracy against the dataset labels
- Top-1 scene-category agreement with each original image
- Paired scene-agreement and confidence metrics on images with successful
  diffusion results
- Mean Top-1 confidence
- Mean inpainting time per image
- Diffusion safety-checker blocks

These classifier scores measure scene-label retention, not pixel-level
reconstruction quality.

## Use the Places365 validation set

Install the project dependencies and the inpainting dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r Diffusion\requirements.txt
.\.venv\Scripts\python.exe -m pip install -r Places365_Benchmark\requirements.txt
```

Download/extract the Places365 validation images and validation label list
from the [Places365 dataset site](http://places2.csail.mit.edu/download.html).
The label list should have one line per image in the format
`relative/image/path.jpg class_index`. Paths are relative to `--data-root`,
or may include a leading `val_256/` or `val/` directory that the script strips
when resolving the images.

## Run

From the repository root, run a deterministic 100-image subset:

```powershell
.\.venv\Scripts\python.exe Places365_Benchmark\benchmark_places365.py `
  --data-root "C:\path\to\places365\val_256" `
  --labels "C:\path\to\places365\places365_val.txt" `
  --limit 100 `
  --output "Places365_Benchmark\results"
```

The first run downloads the Places365-trained RoPE ViT classifier and labels
from Hugging Face. The script
uses Mask2Former person masks for both methods and a shared prompt for the
diffusion results. The output directory contains the inpainted images,
`results.csv` with per-image predictions and timings, and `summary.json` with
aggregate metrics. Start with a small `--limit`: diffusion inference is
computationally expensive, particularly on CPU.

## Use the existing sample photos

By default, the benchmark uses all original photos in
`Diffusion/test-data/`. Existing files whose names end in `_inpainted` or
`_mask` are excluded, so the existing input samples are benchmarked rather
than their prior outputs or masks. These images do not include Places365
scene labels, so ground-truth Top-1/Top-5 accuracy is not reported; scene
category agreement with each original and timings remain available.

```powershell
.\.venv\Scripts\python.exe Places365_Benchmark\benchmark_places365.py `
  --source test-data `
  --output "Places365_Benchmark\test_results"
```

Pass `--limit` to run a smaller subset. Input samples remain in
`Diffusion/test-data/`; the benchmark writes only inpainted results and
metrics into the output folder.

## Use additional InstaPose photos

Use `--source huggingface` to stream up to `--limit` photos from the project's
`JeffL2019/D2KPoseDataset` repository. The dataset does not provide Places365
labels, so this mode reports prediction agreement and timings rather than
ground-truth accuracy.

```powershell
.\.venv\Scripts\python.exe Places365_Benchmark\benchmark_places365.py `
  --source huggingface `
  --limit 10 `
  --inference-steps 5 `
  --output "Places365_Benchmark\huggingface_results"
```

The downloaded source photos are kept under `source_images/` within the
output folder. Each run also creates a labeled original/Telea/diffusion
triptych for every image under `comparisons/individual/` and paginated
contact sheets under `comparisons/`.

If the Stable Diffusion safety checker flags an output, the benchmark records
that item as blocked, continues with the remaining images, and marks its
Diffusion panel as unavailable rather than displaying a generated result.
