"""Step 6 — check the numbers against the actual photographs.

The upright/low threshold was wrong once already, so this step puts source
photos next to their extracted skeletons to confirm the labels are right.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import (POSTURE_THRESHOLD, draw_pose, find_image, knee_drop,
                    load_poses, save_fig)

EXAMPLES = 8      # photos shown across the knee-drop range


def diagnose(data_root):
    """Print the knee-drop spread, then draw skeletons and photos across it."""
    X, index = load_poses(data_root)
    drop = knee_drop(X)

    print("knee drop (torso lengths below the hips):")
    for q in [1, 10, 25, 50, 75, 90, 99]:
        print(f"  {q:>3}% of poses are below {np.percentile(drop, q):.2f}")

    order = np.argsort(drop)

    # Histogram, with sample skeletons from across the range beneath it.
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

    # Photos above, their skeletons below.
    fig, axes = plt.subplots(2, EXAMPLES, figsize=(2.1 * EXAMPLES, 5.6))
    for col, fraction in enumerate(np.linspace(0.01, 0.99, EXAMPLES)):
        i = order[int(len(order) * fraction)]
        photo = index.iloc[i]
        axes[0, col].imshow(Image.open(
            find_image(data_root, photo["part"], photo["filename"])))
        axes[0, col].axis("off")
        axes[0, col].set_title(f"knee drop {drop[i]:.2f}", fontsize=9)
        draw_pose(axes[1, col], X[i])
    plt.suptitle("Source photos and the skeletons pulled out of them")
    plt.tight_layout()
    save_fig(fig, "photos_vs_skeletons.png")
