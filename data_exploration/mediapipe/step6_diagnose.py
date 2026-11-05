"""
Step 6: Check the numbers against the actual photos.

The upright/low cutoff was wrong once already, so this step puts photos next to
their skeletons to confirm the posture labels match what the photos show.

Results:
    data_exploration/mediapipe/figures/knee_drop_check.png       Knee drop spread with sample skeletons
    data_exploration/mediapipe/figures/photos_vs_skeletons.png   Photos next to their skeletons
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (PHOTO_PART, POSTURE_THRESHOLD, draw_pose, knee_drop,
                    load_poses, photos, save_fig)

# Photos shown across the knee drop range
EXAMPLES = 8


def diagnose(out_root):
    """
    Print the knee drop spread, then draw skeletons and photos across that range.

    Args:
        out_root (str): The output folder.
    """
    X, index = load_poses(out_root)
    drop = knee_drop(X)

    print("knee drop (torso lengths below the hips):")
    for q in [1, 10, 25, 50, 75, 90, 99]:
        print(f"  {q:>3}% of poses are below {np.percentile(drop, q):.2f}")

    order = np.argsort(drop)

    # Histogram of knee drop, with 12 example skeletons from low to high
    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(3, 6, height_ratios=[1.3, 1, 1])

    ax = fig.add_subplot(grid[0, :])
    ax.hist(drop, bins=200, range=(-0.5, 2.5), color="#4a7")
    ax.axvline(POSTURE_THRESHOLD, color="crimson", ls="--", lw=2,
               label=f"upright/low cut at {POSTURE_THRESHOLD}")
    ax.set(xlabel="knee drop", ylabel="number of poses",
           title="One peak means a continuum. Two peaks would mean real groups.")
    ax.legend()

    for n, fraction in enumerate(np.linspace(0.02, 0.99, 12)):
        i = order[int(len(order) * fraction)]
        a = fig.add_subplot(grid[1 + n // 6, n % 6])
        draw_pose(a, X[i])
        a.set_title(f"{drop[i]:.2f}", fontsize=9)
    plt.tight_layout()
    save_fig(fig, "knee_drop_check.png")

    # Photos and their skeletons across the knee drop range, all from one zip
    in_part = np.where((index.part == PHOTO_PART).values)[0]
    by_drop = in_part[np.argsort(drop[in_part])]
    picks = [by_drop[int(len(by_drop) * f)] for f in np.linspace(0.01, 0.99, EXAMPLES)]
    images = photos(out_root, PHOTO_PART, [index.filename[i] for i in picks])

    fig, axes = plt.subplots(2, EXAMPLES, figsize=(2.1 * EXAMPLES, 5.6))
    for col, i in enumerate(picks):
        axes[0, col].imshow(images[index.filename[i]])
        axes[0, col].axis("off")
        axes[0, col].set_title(f"knee drop {drop[i]:.2f}", fontsize=9)
        draw_pose(axes[1, col], X[i])
    plt.suptitle(f"Source photos and the skeletons pulled out of them ({PHOTO_PART})")
    plt.tight_layout()
    save_fig(fig, "photos_vs_skeletons.png")
