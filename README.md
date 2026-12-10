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

**Suggesting poses (per user photo).** The photo is encoded the same way, and FAISS returns the 500
most similar library scenes. A greedy DPP then keeps 20 of them that are relevant but varied.

- **Photo with a person.** The person is removed before encoding. The pipeline returns the
  retrieved pose closest to the person's own pose, and the DPP picks 20 poses that differ from each other.
- **Photo of a background only.** The photo is encoded as it is. There is no closest pose, and the
  DPP picks 20 photos whose backgrounds differ from each other.

Each suggestion is a library photo, given by its file name and zip file, together with its pose.

## Setup

```
conda create -n pose python=3.12 -y
conda activate pose
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # GPU; see note below
pip install -r requirements.txt
```

Choose the PyTorch command for your OS and CUDA version at <https://pytorch.org/get-started/locally/>.
On a Mac or a machine without a GPU, skip that line, and `requirements.txt` installs the CPU version.

## Data

The photos are the InstaPose-247k dataset (236,520 images), stored as ten zip files in the public
Hugging Face dataset [`JeffL2019/D2KPoseDataset`](https://huggingface.co/datasets/JeffL2019/D2KPoseDataset).
The code streams one zip at a time, so the full dataset never needs to be on disk.

Everything the pipeline needs is built into `data/library/`, which is not committed:

| File | Contents |
|---|---|
| `index.faiss` | FAISS index with one scene vector per photo |
| `labels.npz` | Photo name and zip file of each index row |
| `embeddings.npz` | The same scene vectors as an array |
| `poses.npz` | One 44-number pose per photo, looked up by photo name |

Building the library runs Mask2Former, Telea, ViT-L/16 and MediaPipe on every photo, so a GPU is
strongly recommended. `BATCH_SIZE` in `src/build_library.py` is set for an 80 GB GPU (A100). Lower
it on smaller GPUs.

## Usage

Run everything from the repository root.

**Build the library**

```
python src/build_library.py
```

**Suggest poses for a photo**

```python
import sys
sys.path.insert(0, "src")

from PIL import Image
from baseline_pose_pipeline import suggest_poses

if __name__ == "__main__":
    image = Image.open("photo.jpg").convert("RGB")
    nearest, diverse = suggest_poses(image)
    print(nearest)   # closest pose to the person, or None if there is no person
    print(diverse)   # 20 varied suggestions, each with pose, name, and part
```

MediaPipe runs in separate processes, so a script that calls `suggest_poses` needs the
`if __name__ == "__main__":` line on macOS and Windows.

**Evaluations and tests**

```
python data_exploration/data_exploration_main.py data
python evaluation/encoder_comparison/compare_encoders.py data
python evaluation/pose_retrieval/evaluate_neighbor_pool_mean.py --output-dir data/neighbor_pool_mean
pytest tests
```

See `evaluation/README.md` for every evaluation and its result.

## Repository structure

```
PoseSuggestion/
├── src/                  The pipeline: masking, inpainting, encoding, indexing, poses, Greedy DPP
├── data_exploration/     Pose extraction and analysis of the dataset (MediaPipe)
├── evaluation/           Comparisons and tests behind our design choices
│   ├── encoder_comparison/     CNN vs. vision transformer on Places365
│   ├── inpainting_benchmark/   Telea vs. diffusion inpainting
│   ├── mask_comparison/        Mask2Former vs. YOLO26 masks
│   └── pose_retrieval/         Do similar scenes suggest similar poses, and how varied is the DPP
├── experimentation/      Alternatives we tried and set aside
│   ├── diffusion/              Stable Diffusion inpainting
│   ├── yolo26/                 A lighter pipeline with YOLO26 models
│   ├── recommend_poses/        An earlier version of the online pipeline
│   ├── scene_only_index/       Builds the scene index without the pose library
│   └── pose_guidance/          Plain-language instructions for a suggested pose
├── tests/                Tests for the pipeline and evaluations, using small fake data
├── assets/               Images used in this README
├── data/                 Downloaded data and the built library (not committed)
└── requirements.txt
```

`data_exploration/`, `evaluation/`, and `experimentation/` each have a README describing what is inside.

## Sample output

The pipeline on two inputs. The top row is a photo with a person, and the bottom row is a background
only. Each row shows the input, 9 of the 200 most similar library scenes, the closest pose when there
is a person, and the 5 suggestions kept by the greedy DPP.

![Start to finish](assets/start_to_finish.png)

## Team

Jeff Luong, Jesse Ingraham, Desirae Sidney, Tarun Sudabathula
