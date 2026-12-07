# Evaluation

Comparisons behind the main design choices in `src/`. Each folder has its own README with run commands.

| Folder | Question | Compares |
|---|---|---|
| `encoder_comparison/` | Which model should encode the scenes? | ResNet-50 and ResNet-152 (CNNs) vs. ViT-B/16 and ViT-L/16 (vision transformers) |
| `inpainting_benchmark/` | Which method should fill in the person? | Telea vs. Stable Diffusion inpainting |
| `mask_comparison/` | Which model should mask the person? | Mask2Former vs. YOLO26 |
| `pose_guidance/` | Do the guidance sentences match the photos? | Generated descriptions vs. real photos |
| `pose_retrieval/` | Is a pose from the nearest scenes closer to the input pose than a pose from the whole library, how does that change with the size of the neighbor pool, is a Greedy DPP pose closer than a random neighbor, and is a DPP subset more diverse than a random subset? | `evaluate_neighbor_vs_library_pose.py`, `evaluate_neighbor_vs_library_pose_sweep.py`, `evaluate_dpp_vs_neighbor_pose.py`, and `evaluate_dpp_vs_neighbor_diversity.py` |

Run everything from the repository root. Large downloads and outputs go in `data/`, which is not committed.

## encoder_comparison/

Encodes 1,300 Places365 photos (the InstaPose paper's 13 everyday scenes, 100 each) with four
ImageNet models, then checks how often each photo's closest matches are the same kind of scene.

**Result:** the vision transformers do better than the CNNs. ViT-L/16 finds the right scene as its
closest match 75.1% of the time vs. 72.5% for ResNet-50, and 71.2% vs. 65.6% among the 10 closest.
The gap is much smaller than the paper reports, and bigger models in the same family barely help.
We use ViT-L/16, as the paper does.

## inpainting_benchmark/

Removes the person with Telea and with Stable Diffusion, then checks whether a Places365 scene
classifier still recognizes the scene. Includes small sample runs (`test_results/`, `huggingface_results/`).

**Result so far:** on a 10-photo sample, Telea kept the scene more often than diffusion, diffusion
took far longer per photo, and the diffusion safety filter blocked 3 of the 10 photos. The sample is
small, but together with the cost of running diffusion on the full library, this is why the main
pipeline uses Telea (as the paper does) and diffusion is in `experimentation/`.

## mask_comparison/

| Script | What it does |
|---|---|
| `compare_coco_masks.py` | Scores both maskers against labeled people in COCO photos |
| `compare_supervisely_masks.py` | Scores both maskers against labeled people in the Supervisely Persons dataset |
| `compare_person_masks.py` | Shows both maskers side by side on random InstaPose photos |
| `compare_model_flops.py` | Counts how much computation each masker needs per photo |

Mask2Former (Swin-Large) is the paper's masker and is used in `src/`. YOLO26 is a much smaller model,
kept in `experimentation/yolo26/` as a lighter option.
