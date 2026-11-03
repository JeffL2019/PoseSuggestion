"""Compare CNN and ViT scene encoders the way the InstaPose paper did.

Four frozen ImageNet models: ResNet-50 and ResNet-152 (CNNs), ViT-B/16 and
ViT-L/16 (vision transformers). Each encodes the same 1,300 Places365 photos:
the paper's 13 everyday scenes, 100 photos each. Every photo then searches the
other 1,299, and a hit is a match from the same scene.

    python CNN_encoder/compare_encoders.py data

Places365 (about 500 MB) and the model weights download the first time.
Results go in CNN_encoder/results/.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models
from torchvision.datasets import Places365

HERE = Path(__file__).resolve().parent
BATCH_SIZE = 32

# name: (family, builder, ImageNet weights, the head layer to drop)
MODELS = {
    "ResNet-50": ("CNN", models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1, "fc"),
    "ResNet-152": ("CNN", models.resnet152, models.ResNet152_Weights.IMAGENET1K_V1, "fc"),
    "ViT-B/16": ("ViT", models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1, "heads"),
    "ViT-L/16": ("ViT", models.vit_l_16, models.ViT_L_16_Weights.IMAGENET1K_V1, "heads"),
}

# The paper's 13 scenes, as Places365 names them.
CATEGORIES = {
    "beach": "/b/beach",
    "bridge": "/b/bridge",
    "cafe": "/c/coffee_shop",
    "forest": "/f/forest/broadleaf",
    "garden": "/f/formal_garden",
    "kitchen": "/k/kitchen",
    "library": "/l/library/indoor",
    "living room": "/l/living_room",
    "mountain": "/m/mountain",
    "office": "/o/office",
    "park": "/p/park",
    "shopping mall": "/s/shopping_mall/indoor",
    "urban street": "/s/street",
}

# The paper's four metrics all go in the CSV. The chart shows two, in plain words.
CHART = {
    "top-1 acc": "Accuracy of matching the same scene\nfor one image",
    "top-10 prec": "Accuracy of matching the same scene\nfor 10 images",
}
FAMILY_COLORS = {"CNN": "#2a78d6", "ViT": "#eb6834"}    # colour-blind-safe pair


class SceneEmbedder:
    """One frozen ImageNet model with its classification head removed."""

    def __init__(self, name):
        """Load the named model. CUDA is used when it is available."""
        _, build, weights, head = MODELS[name]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build(weights=weights)
        setattr(self.model, head, torch.nn.Identity())    # keep features, not class scores
        self.model.eval().to(self.device)
        # The resize, crop, and normalization these weights were trained with.
        self.transform = weights.transforms()

    def __call__(self, images):
        """Embed a list of RGB photos. Returns a numpy array, one row per photo."""
        frames = torch.stack([self.transform(image) for image in images])
        with torch.no_grad():
            return self.model(frames.to(self.device)).float().cpu().numpy()


def places13(data_root):
    """Paths and scene labels (0-12) of the 1,300 Places-13 photos."""
    places = Places365(Path(data_root) / "places365", split="val", small=True, download=True)
    wanted = {places.class_to_idx[name]: label for label, name in enumerate(CATEGORIES.values())}
    picked = [(path, wanted[idx]) for path, idx in places.imgs if idx in wanted]
    return [path for path, _ in picked], np.array([label for _, label in picked])


def embed(name, paths, cache_dir):
    """Encode every photo with one model, reusing a saved copy if there is one."""
    cache = Path(cache_dir) / (name.replace("/", "_") + ".npy")
    if cache.exists():
        return np.load(cache)

    start = time.time()
    embedder = SceneEmbedder(name)
    rows = []
    for i in range(0, len(paths), BATCH_SIZE):
        rows.append(embedder([Image.open(p).convert("RGB") for p in paths[i:i + BATCH_SIZE]]))
    embeddings = np.concatenate(rows)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, embeddings)
    print(f"{name}: encoded {len(paths)} photos in {time.time() - start:.0f}s")
    return embeddings


def per_photo_scores(embeddings, labels):
    """Each photo searches all the others. Returns each photo's score on each metric."""
    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarity = unit @ unit.T                      # cosine, same as FAISS IndexFlatIP
    np.fill_diagonal(similarity, -np.inf)           # a photo can't match itself
    nearest = np.argsort(-similarity, axis=1)[:, :10]
    same = labels[nearest] == labels[:, None]       # (photos, 10): True where same scene
    return {
        "top-1 acc": same[:, 0],                    # is the closest match right? (1 or 0)
        "top-5 acc": same[:, :5].any(axis=1),       # is any of the closest 5 right?
        "top-5 prec": same[:, :5].mean(axis=1),     # share of the closest 5 that are right
        "top-10 prec": same[:, :10].mean(axis=1),   # share of the closest 10 that are right
    }


def plot(table, out_path):
    """One panel per chart metric: a bar per model, coloured CNN or ViT."""
    names = list(MODELS)
    # Each model's name with its parameter count underneath, e.g. "ResNet-50\n(25.6M)".
    tick_labels = [f"{name}\n({MODELS[name][2].meta['num_params'] / 1e6:.1f}M)" for name in names]
    fig, axes = plt.subplots(1, len(CHART), figsize=(12, 5.6), sharey=True)
    for ax, (metric, question) in zip(axes, CHART.items()):
        rows = table[table.metric == metric].set_index("model").loc[names]
        ax.bar(names, rows.score, 0.65, color=[FAMILY_COLORS[f] for f in rows.family])
        for x, score in enumerate(rows.score):
            ax.text(x, score + 1.5, f"{score:.1f}%", ha="center", fontsize=12, color="#0b0b0b")
        ax.set_xticks(range(len(names)), tick_labels)
        ax.set_title(question, fontsize=13, color="#0b0b0b")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", labelsize=11, length=0, colors="#0b0b0b")
        ax.tick_params(axis="y", colors="#52514e", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_ylabel("photos (%)", color="#52514e")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    fig.legend(handles, ["CNN", "Vision transformer"], ncol=2, frameon=False,
               loc="upper right", bbox_to_anchor=(0.99, 0.99))
    fig.suptitle("Testing CNN and ViT on Places365 dataset", x=0.01, y=0.97, ha="left",
                 fontsize=16, color="#0b0b0b")
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.07, right=0.99, wspace=0.08)
    fig.savefig(out_path, dpi=200, facecolor="white")
    print(f"wrote {out_path}")


def main(data_root):
    paths, labels = places13(data_root)
    print(f"Places-13: {len(paths)} photos in {len(CATEGORIES)} scenes")

    rows = []
    for name, (family, *_) in MODELS.items():
        scores = per_photo_scores(embed(name, paths, Path(data_root) / "encoder_comparison"), labels)
        for metric, v in scores.items():
            # ci95: the 95% margin of error, kept in the CSV for the written report.
            rows.append({"model": name, "family": family, "metric": metric,
                         "score": 100 * v.mean(), "ci95": 100 * 1.96 * v.std() / np.sqrt(len(v))})
    table = pd.DataFrame(rows)

    results = HERE / "results"
    results.mkdir(exist_ok=True)
    table.to_csv(results / "places13_scores.csv", index=False)

    print()
    print(table.pivot(index="model", columns="metric", values="score")
          .loc[list(MODELS), list(scores)].round(1).to_string())
    plot(table, results / "places13_scores.png")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Give a data folder, e.g. python CNN_encoder/compare_encoders.py data")
    main(sys.argv[1])
