# PoseSuggestion

Scene-aware pose suggestions. Given a photo of a place, the system returns poses that real people
used in similar-looking places.

Capstone project for COMP 549 / DSCI 535, Rice University. It rebuilds and tests the pipeline from
[InstaPose](https://openaccess.thecvf.com/content/ICCV2025W/SAUAFG/papers/Ji_InstaPose_Scene-Aware_Pose_Recommendation_via_Vision_Transformers_and_Diversity-Optimized_Reranking_ICCVW_2025_paper.pdf)
(Ji & Hsiao, ICCV Workshops 2025).

![Pipeline overview](assets/pipeline_overview.png)

## How it works

**Building the library (once, offline).** Every photo in the InstaPose-247k dataset is processed:

1. **Mask** the person (Mask2Former).
2. **Inpaint** the masked area so only the background is left (Telea).
3. **Encode** the background into a 1,024-number vector (ViT-L/16).
4. **Index** all vectors with FAISS for fast similarity search.

In the same pass, each original photo's pose is found with MediaPipe and saved to a pose library,
keyed by the same photo name and zip file as the index.

**Suggesting poses (per user photo).** The user's photo goes through the same mask, inpaint and
encode steps. FAISS returns the 500 most similar library scenes, a greedy DPP keeps 20 that are
relevant but varied, and the poses from those 20 photos are returned. Each pose also comes with
plain-language guidance: a description of the pose if no one is in the photo, or step-by-step changes
from the person's current pose if someone is.

## Repository structure

```
PoseSuggestion/
├── src/                  The main pipeline: data loading, masking, inpainting, encoding, indexing
├── data_exploration/     Pose extraction and analysis of the dataset (MediaPipe)
├── evaluation/           Comparisons behind our design choices
│   ├── encoder_comparison/     CNN vs. vision transformer on Places365
│   ├── inpainting_benchmark/   Telea vs. diffusion inpainting
│   └── mask_comparison/        Mask2Former vs. YOLO26 masks
├── experimentation/      Alternatives we tried and set aside (diffusion inpainting, YOLO26)
├── assets/               Images used in this README
├── data/                 Downloaded data and outputs (not committed)
├── MMFL_Inpainting/      Isolated adapter for MMFL text-guided inpainting
├── PowerPaint_Inpainting/ PowerPaint v2 object-removal adapter
├── Places365_Benchmark/  Telea and diffusion inpainting benchmark
└── requirements.txt
```

Each folder has its own README with details and run commands.

## Setup

```
conda create -n pose python=3.12 -y
conda activate pose
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # GPU; see note below
pip install -r requirements.txt
```

Choose the PyTorch command for your OS and CUDA version at <https://pytorch.org/get-started/locally/>.
On a Mac or a machine without a GPU, skip that line; `requirements.txt` installs the CPU version.

## Data

The photos are the InstaPose-247k dataset (236,520 images), stored as ten zip files in the public
Hugging Face dataset [`JeffL2019/D2KPoseDataset`](https://huggingface.co/datasets/JeffL2019/D2KPoseDataset).
The code streams one zip at a time, so the full dataset never needs to be on disk.

Everything the code writes (embeddings, the FAISS index, extracted poses) goes into `data/`.

## Usage

Run everything from the repository root.

```
python src/build_library.py                    # build the scene library and the pose library
python data_exploration/data_exploration_main.py data
python evaluation/encoder_comparison/compare_encoders.py data
```

For a background-only reranking baseline, pass retrieved scene embeddings directly
to the comparison DPP. This path does not read or use the pose library:

```python
from greedy_dpp import greedy_dpp_background_only

selected = greedy_dpp_background_only(
    background_embeddings,  # shape (N, D), one retrieved scene per row
    similarity_scores,      # shape (N,), one scene-relevance score per row
    top_k=20,
)
```

## Team

Jeff Luong, Jesse Ingraham, Desirae Sidney, Tarun Sudabathula
