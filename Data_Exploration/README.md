# Data Exploration

Extracts the pose from every photo in the dataset and checks what kinds of poses it contains.
The pose vectors made here are also the pose library the pipeline returns suggestions from.

## How to run

From the repository root, giving a folder for the results:

```
python data_exploration/data_exploration_main.py data        # 12 clusters
python data_exploration/data_exploration_main.py data 8      # 8 clusters
```

Photos stream from Hugging Face, so no local copy is needed (set `HF_TOKEN` first).
Figures are saved in `mediapipe/figures/`. Everything else goes in `data/extracted/`, which is not committed.

- **Step 1 takes hours.** It runs MediaPipe on all 236K photos, downloading the ten 370 MB zip
  files one at a time. Results are saved per zip, so a rerun skips zips that are already done.
  The MediaPipe model downloads itself the first time.
- **Steps 4 and 6 show real photos.** These all come from one zip (`instapose_img_247k_part_01`),
  so only that one file is downloaded. It is kept in `data/hf_cache/` and reused.

## mediapipe/

| File | What it does |
|---|---|
| `step1_extract.py` | Finds the pose (33 landmarks) in every photo with MediaPipe |
| `step2_normalize.py` | Turns the landmarks into 44-number pose vectors |
| `step3_sweep.py` | Checks how many groups the poses fall into (inertia, silhouette, Davies-Bouldin) |
| `step4_cluster.py` | Groups the poses with k-means and shows each group |
| `step5_plot.py` | Flattens the poses to 2D with PCA so they can be plotted |
| `step6_diagnose.py` | Checks the posture labels against the actual photos |
| `common.py` | Shared settings and helpers |

```
photos -> 33 landmarks -> 44 numbers per pose -> group them -> plot and check
          (step 1)         (step 2)              (steps 3, 4)   (steps 5, 6)
```

**Step 2 is the important one.** Raw landmark coordinates also record where the person stood and how
far away the camera was. So each pose has its hips moved to the origin, its torso scaled to length 1,
and its spine rotated upright. After that, two people in the same pose have the same numbers no matter
how they were photographed. The 11 face points are dropped, leaving 22 points with an x and a y each:
44 numbers per pose.

## Results

- **236,520 photos, 236,515 with a pose** (MediaPipe found no one in 5).
- **Posture:** 48% upright (standing), 52% low (seated, kneeling, or crouching). Standing poses form one
  tight peak, while low poses are spread over a wide range.
- **Orientation:** 92.5% of people face the camera, so side and back poses are rare.
- **Poses don't fall into clear types.** Silhouette never goes above 0.25 (above 0.5 would mean clear
  groups), Davies-Bouldin never drops below 1.74, and inertia has no sharp bend. The number of clusters
  (k) is therefore a choice for presentation, not a structure found in the data.
- **The poses are fairly simple.** 8 of the 44 dimensions explain 92% of the variation, because joints
  move together.

## Figures

| Figure | Shows |
|---|---|
| `cluster_sweep.png` | The three cluster scores for each k |
| `cluster_centroids.png` | The average pose of each cluster |
| `cluster_examples.png` | Real photos closest to each cluster's average |
| `pose_space.png` | Poses flattened to 2D, colored by cluster and by knee drop |
| `knee_drop_check.png` | How far the knees sit below the hips, and the upright/low cutoff |
| `photos_vs_skeletons.png` | Photos next to their extracted skeletons |

## pose_embeddings/

An alternative pose extraction we tried. It reads photos from a local folder, keeps all
33 landmarks, and reduces each pose to 16 numbers with PCA. It uses the older MediaPipe API, so it
needs `mediapipe<0.10.21` in its own environment (see `pose_embeddings_requirements.txt`).
