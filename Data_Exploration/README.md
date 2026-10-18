# Data_Exploration

Six steps, one file each. Run from the repo root:

```bash
python data_exploration_main.py "data/274k"        # uses default k=12
python data_exploration_main.py "data/274k" 8      # k=8
```

Figures land in `Data_Exploration/figures/`. Data stays on the drive.

| file | step | what it does |
|---|---|---|
| `step1_check.py` | 1 | counts the images and detected poses in each part |
| `step2_normalize.py` | 2 | turns raw landmarks into 44-number pose vectors |
| `step3_sweep.py` | 3 | asks how many groups the poses fall into |
| `step4_cluster.py` | 4 | k-means, plus the centroid and example figures |
| `step5_plot.py` | 5 | PCA down to 2D so pose space can be drawn |
| `step6_diagnose.py` | 6 | checks the numbers against real photographs |
| `common.py` | — | the landmark table, loading, drawing |

`common.py` exists so the 22-landmark table and the skeleton drawing are
written once rather than pasted into three steps.

## The idea

```
photos -> 33 landmarks -> 44 numbers per pose -> group them -> look at it
          (done already)   (step 2)              (3 and 4)     (5 and 6)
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

```bash
conda create -n pose python=3.12 -y --solver=classic
conda activate pose
pip install numpy pandas pyarrow matplotlib pillow scikit-learn
```

The landmark extraction is already done and its code is not in this folder, so
mediapipe is not needed to run the exploration.

## Results so far

236,532 images, 236,423 usable poses. Poses vary smoothly rather than falling
into types: the inertia curve has no bend, silhouette peaks at 0.22, and knee
drop has a single peak with a long tail through sitting and crouching, checked
against the source photographs. Orientation averages 0.714, so the library is
mostly front-facing, with profile poses around 3%.
