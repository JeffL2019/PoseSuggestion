"""Step 3: get the groups the poses fall into

There is no ground truth, so there is not a way to measure accuracy. These scores
measure separation, how tight each group is and how far apart the groups sit.

inertia: how tightly packed each cluster is
silhouette: how clearly separated the clusters are
davies-bouldin: cluster width versus the gaps between them
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from common import load_poses, save_fig

# k values to try
KS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 32]
 
def sweep(data_root):
    """Score k-means at each k and plot the scores against k."""
    X, _ = load_poses(data_root)
 
    # Silhouette on all 236k poses is far too slow, so score a sample.
    pick = np.random.default_rng(0).choice(len(X), min(10000, len(X)),
                                           replace=False)
    sample = X[pick]
 
    rows = []
    print(f"{'k':>4} {'inertia':>12} {'silhouette':>11} {'davies-bouldin':>15}")
    for k in KS:
        km = MiniBatchKMeans(k, random_state=0, n_init=5, batch_size=4096).fit(X)
        labels = km.predict(sample)
        rows.append({"k": k,
                     "inertia": km.inertia_,
                     "silhouette": silhouette_score(sample, labels),
                     "davies_bouldin": davies_bouldin_score(sample, labels)})
        print(f"{k:>4} {rows[-1]['inertia']:>12.0f} "
              f"{rows[-1]['silhouette']:>11.3f} "
              f"{rows[-1]['davies_bouldin']:>15.3f}")
 
    scores = pd.DataFrame(rows)
 
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
 
    axes[0].plot(scores.k, scores.inertia, "o-")
    axes[0].set(xlabel="k", ylabel="inertia",
                title="Inertia\nhow tightly packed each cluster is")
 
    axes[1].plot(scores.k, scores.silhouette, "o-", color="#c43")
    axes[1].set(xlabel="k", ylabel="silhouette", ylim=(0, 1),
                title="Silhouette — higher is better"
                      "\nhow clearly separated the clusters are")
 
    axes[2].plot(scores.k, scores.davies_bouldin, "o-", color="#484")
    axes[2].set(xlabel="k", ylabel="Davies-Bouldin",
                title="Davies-Bouldin — lower is better"
                      "\ncluster width versus the gaps between them")
 
    for ax in axes:
        ax.grid(alpha=0.25)
    plt.tight_layout()
    save_fig(fig, "cluster_sweep.png")
 
    best = scores.k[scores.silhouette.idxmax()]
    print(f"\nsharpest bend in inertia at k={find_bend(scores.k, scores.inertia)}")
  
def find_bend(ks, values):
    """The k furthest below a straight line from the first point to the last."""
    x = np.array(ks, float)
    y = np.array(values, float)
    x = (x - x.min()) / (x.max() - x.min())
    y = (y - y.min()) / (y.max() - y.min())
    distance = np.abs((y[-1] - y[0]) * (x - x[0]) - (x[-1] - x[0]) * (y - y[0]))
    return list(ks)[int(np.argmax(distance))]