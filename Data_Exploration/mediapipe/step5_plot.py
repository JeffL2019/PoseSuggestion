"""
Step 5: Flatten the 44-number poses down to 2D with PCA so they can be plotted.

PCA finds the two directions along which the poses differ most, and every pose
is plotted on those two axes.

Results:
    data_exploration/mediapipe/figures/pose_space.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from common import knee_drop, load_poses, out_dir, save_fig

# Number of poses drawn, out of 236k, so the plot stays readable
SAMPLE = 40000


def plot(out_root):
    """
    Plot the poses in 2D, colored by cluster and by knee drop.

    Args:
        out_root (str): The output folder.
    """
    X, _ = load_poses(out_root)
    labels = pd.read_parquet(
        out_dir(out_root) / "cluster_assignments.parquet").cluster.values

    pca = PCA().fit(X)
    coords = pca.transform(X)[:, :2]
    spread = np.cumsum(pca.explained_variance_ratio_)
    print(f"the first 2 of 44 directions carry {spread[1]*100:.1f}% of the variation")

    pick = np.random.default_rng(0).choice(len(X), min(SAMPLE, len(X)),
                                           replace=False)
    xy2 = coords[pick]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    k = labels.max() + 1
    axes[0].scatter(xy2[:, 0], xy2[:, 1], c=labels[pick],
                    cmap=plt.get_cmap("tab20", k), s=2, alpha=0.35, linewidths=0)
    axes[0].set(xlabel="PC 1", ylabel="PC 2", title=f"Coloured by cluster (k={k})")

    dots = axes[1].scatter(xy2[:, 0], xy2[:, 1], c=knee_drop(X)[pick],
                           cmap="viridis", s=2, alpha=0.45, linewidths=0,
                           vmin=-0.5, vmax=1.0)
    plt.colorbar(dots, ax=axes[1], label="knee drop")
    axes[1].set(xlabel="PC 1", ylabel="PC 2",
                title="Coloured by knee drop\n(a smooth fade means a continuum)")

    axes[2].plot(range(1, 45), spread * 100, "o-", ms=3)
    axes[2].axhline(90, color="crimson", ls="--", lw=1.2)
    axes[2].set(xlabel="number of dimensions", ylabel="variation explained (%)",
                title="How many dimensions do the poses really use?")
    axes[2].grid(alpha=0.3)

    plt.suptitle(f"Pose space - {len(X)} poses flattened to 2D")
    plt.tight_layout()
    save_fig(fig, "pose_space.png")
