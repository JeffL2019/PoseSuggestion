# Data_Exploration

One folder per pose model, so the two can be compared on the same photos:

| folder | model | status |
|---|---|---|
| `mediapipe/` | MediaPipe Pose Landmarker (33 landmarks) | done |
| `yolo26/` | YOLO26 pose | next |

Photos stream from the Hugging Face dataset
[JeffL2019/D2KPoseDataset](https://huggingface.co/datasets/JeffL2019/D2KPoseDataset)
through `temp-inbox/instapose_zip_dataset.py`, so nobody needs a local copy.
Run from the repo root, giving a folder for the results:

```bash
python data_exploration_main.py data        # default k=12
python data_exploration_main.py data 8      # k=8
```

Figures land in `Data_Exploration/mediapipe/figures/`. Everything else (landmarks,
pose vectors, the downloaded example shard) goes in the output folder, which is
gitignored.

## mediapipe/

Six steps, one file each.

| file | step | what it does |
|---|---|---|
| `step1_extract.py` | 1 | streams every photo from Hugging Face and finds its pose |
| `step2_normalize.py` | 2 | turns raw landmarks into 44-number pose vectors |
| `step3_sweep.py` | 3 | asks how many groups the poses fall into |
| `step4_cluster.py` | 4 | k-means, plus the centroid and example figures |
| `step5_plot.py` | 5 | PCA down to 2D so pose space can be drawn |
| `step6_diagnose.py` | 6 | checks the numbers against real photographs |
| `common.py` | — | the landmark table, loading, drawing, fetching photos |

**Step 1 takes hours** — it runs MediaPipe on all 236K photos, downloading the
ten 370 MB shards one at a time. Results are saved per shard, so a rerun skips
shards that are already done, and once all ten are done step 1 downloads
nothing. The MediaPipe model downloads itself the first time.

**Steps 4 and 6 show real photos.** Those all come from one shard
(`instapose_img_247k_part_01`), so drawing them downloads one 370 MB file
instead of all ten. It's kept in the output folder, so later runs reuse it.

## The idea

```
photos -> 33 landmarks -> 44 numbers per pose -> group them -> look at it
          (step 1)         (step 2)              (3 and 4)     (5 and 6)
```

**Step 2 is the one that matters.** Raw landmark coordinates say where the
subject stood and how close the camera was, neither of which describes a pose.
So each pose gets its hips moved to the origin, its torso scaled to 1 unit, and
its spine rotated upright. After that, two people in the same pose have the
same numbers no matter how they were photographed. The 11 face landmarks are
dropped, leaving 22 points, each with an x and a y: 44 numbers per pose.

**Step 3 found the main result.** No number of clusters fits better than any
other — inertia falls in a near-straight line and silhouette never passes 0.5.
The poses form a continuum, like height rather than blood type. So `k` is a
choice made for presentation, not a structure discovered in the data, and the
report should say so.

## Figures

| figure | shows |
|---|---|
| `cluster_sweep.png` | the scores against k, and whether an elbow exists |
| `cluster_centroids.png` | the average pose of each cluster |
| `cluster_examples.png` | real photos closest to each cluster average |
| `pose_space.png` | poses flattened to 2D, by cluster and by knee drop |
| `knee_drop_check.png` | the knee-drop spread and the upright/low cut |
| `photos_vs_skeletons.png` | source photos beside their extracted skeletons |

## Setup

Requires Python 3.12.

```bash
conda create -n pose python=3.12 -y
conda activate pose
pip install -r requirements.txt
```

## Results so far (MediaPipe)

236,532 images, 236,423 usable poses. Poses vary smoothly rather than falling
into types: the inertia curve has no bend, silhouette peaks at 0.22, and knee
drop has a single peak with a long tail through sitting and crouching, checked
against the source photographs. Orientation averages 0.714, so the library is
mostly front-facing, with profile poses around 3%.
