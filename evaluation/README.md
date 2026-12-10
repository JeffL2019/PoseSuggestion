# Evaluation

Comparisons behind the main design choices in `src/`. Each section below lists what a folder holds and how to run it.

| Folder | Question | Compares |
|---|---|---|
| `encoder_comparison/` | Which model should encode the scenes? | ResNet-50 and ResNet-152 (CNNs) vs. ViT-B/16 and ViT-L/16 (vision transformers) |
| `inpainting_benchmark/` | Which method should fill in the person? | Telea vs. Stable Diffusion inpainting |
| `mask_comparison/` | Which model should mask the person? | Mask2Former vs. YOLO26 |
| `pose_retrieval/` | Do similar scenes suggest similar poses, and does the greedy DPP add variety? | Poses from the most similar scenes vs. random library poses, and DPP picks vs. random picks |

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

## pose_retrieval/

Uses every library photo as a query, with the photo itself removed from its own results, and compares
its pose with the poses of the scenes FAISS retrieves. Pose difference is the mean squared joint distance
between two normalized poses, where lower means more alike. The scripts read the library from
`data/library/` and write their results to the folder given by `--output-dir`.

| Script | What it does |
|---|---|
| `evaluate_neighbor_pool_mean.py` | Mean pose difference to the k most similar scenes, for k from 1 to 1,000, vs. random photos |
| `plot_neighbor_pool_mean.py` | Draws the chart from `evaluate_neighbor_pool_mean.py` |
| `evaluate_neighbor_vs_library_pose.py` | A pose from the 200 most similar scenes vs. a random library pose |
| `evaluate_neighbor_vs_library_pose_sweep.py` | The same comparison at each neighbor-pool size |
| `evaluate_dpp_vs_neighbor_pose.py` | How close a DPP pick is to the query pose, vs. a random pick from the same scenes |
| `evaluate_dpp_vs_neighbor_diversity.py` | How varied the 5 DPP picks are, vs. 5 random picks from the same scenes |
| `retrieval.py` | Shared code for loading the library and searching the index |

```
python evaluation/pose_retrieval/evaluate_neighbor_pool_mean.py --output-dir data/neighbor_pool_mean
python evaluation/pose_retrieval/plot_neighbor_pool_mean.py --curve data/neighbor_pool_mean/curve.csv --output data/neighbor_pool_mean/neighbor_mean_by_pool.png
```

**Result:** poses from similar scenes are closer to the query pose than random poses. The single most
similar scene gives a mean difference of about 0.51, compared with 0.62 for a random photo, and the gap
shrinks as less similar scenes are included (about 0.58 at 1,000 scenes). The DPP picks are more varied
than random picks for 98.8% of photos, at the cost of being less close to the query pose, which is
expected since the DPP spreads its picks apart. Full numbers are in `pose_retrieval/results.md`.
