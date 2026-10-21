"""Step 4: group the poses with k-means and show what each group looks like."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from common import PHOTO_PART, draw_pose, load_poses, out_dir, photos, save_fig

# photos shown per cluster
EXAMPLES = 5

def cluster(out_root, k=12):
    """Fit k-means, then draw each group's average pose and nearest photos."""
    X, index = load_poses(out_root)
    print(f"clustering {len(X)} poses into {k} groups")

    km = KMeans(k, random_state=0, n_init=10).fit(X)
    index["cluster"] = km.labels_

    sizes = pd.Series(km.labels_).value_counts()
    for c in range(k):
        print(f"  cluster {c:>2}: {sizes[c]:>7} poses ({sizes[c]/len(X)*100:.1f}%)")

    # Biggest group first, so the figures read in a sensible order.
    order = sizes.index.tolist()

    # One skeleton per group (average of every pose in the cluster)
    rows = (k + 5) // 6
    fig, axes = plt.subplots(rows, 6, figsize=(14, 2.9 * rows))
    axes = axes.ravel()
    for ax, c in zip(axes, order):
        draw_pose(ax, km.cluster_centers_[c])
        ax.set_title(f"cluster {c}\n{sizes[c]/len(X)*100:.1f}%", fontsize=9)
    for ax in axes[k:]:
        ax.axis("off")
    plt.suptitle("The average pose of each cluster")
    plt.tight_layout()
    save_fig(fig, "cluster_centroids.png")

    # Show real photos from each group: the closest few within one shard, so
    # only that shard has to be downloaded.
    distances = km.transform(X)
    in_part = (index.part == PHOTO_PART).values
    picks = []
    for c in order:
        members = np.where((km.labels_ == c) & in_part)[0]
        picks.append(members[np.argsort(distances[members, c])[:EXAMPLES]])
    images = photos(out_root, PHOTO_PART, [index.filename[i] for p in picks for i in p])

    fig, axes = plt.subplots(k, EXAMPLES, figsize=(1.9 * EXAMPLES, 2.0 * k))
    for row, (c, closest) in enumerate(zip(order, picks)):
        for col, i in enumerate(closest):
            ax = axes[row, col]
            ax.axis("off")
            ax.imshow(images[index.filename[i]])
            if col == 0:
                ax.set_title(f"cluster {c}", fontsize=9, loc="left")
    plt.suptitle(f"The photos closest to each cluster's average\n(from {PHOTO_PART})")
    plt.tight_layout()
    save_fig(fig, "cluster_examples.png")

    index[["filename", "part", "cluster"]].to_parquet(
        out_dir(out_root) / "cluster_assignments.parquet", index=False)
    print("saved cluster_assignments.parquet")
