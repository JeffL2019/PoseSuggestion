#!/usr/bin/env python3
"""Extract 33 MediaPipe pose landmarks and build PCA embeddings / KMeans clusters.

Run:
  python pose_embeddings.py "D2KPoseDataset" --output "Pose_Embeddings/output" --limit 20
  python pose_embeddings.py "Telea_Inpainting/test-data" --output "Pose_Embeddings/test-output"

MediaPipe's legacy Solutions Pose API is required (mediapipe<0.10.21).
This script analyzes original images, not person-removed/inpainted outputs.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXCLUDED_PARTS = {"_inpainted", "_mask", "_telea", "_result"}


def find_images(root: Path):
    """Find original images recursively, excluding masks and inpainted outputs."""
    if root.is_file():
        if root.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Not a supported image: {root}")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    images = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if any(marker in path.stem.lower() for marker in EXCLUDED_PARTS):
            continue
        images.append(path)
    return images


def normalize_keypoints(points: np.ndarray) -> np.ndarray:
    """Translate hip midpoint to origin, scale by torso/shoulder span.

    Input/output shape: (33, 2). Retains left/right body joint identities.
    """
    if points.shape != (33, 2):
        raise ValueError("Expected a 33 x 2 keypoint array")
    hips = (points[23] + points[24]) / 2.0
    shoulders = (points[11] + points[12]) / 2.0
    torso = float(np.linalg.norm(shoulders - hips))
    shoulder_width = float(np.linalg.norm(points[11] - points[12]))
    scale = max(torso, shoulder_width, 1e-6)
    return ((points - hips) / scale).astype(np.float32)


def extract_pose(image_path: Path, pose_model):
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = pose_model.process(rgb)
    if not result.pose_landmarks:
        return None
    landmarks = result.pose_landmarks.landmark
    xy = np.array([[p.x, p.y] for p in landmarks], dtype=np.float32)
    visibility = np.array([p.visibility for p in landmarks], dtype=np.float32)
    return xy, visibility


def save_csv(path: Path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def run(dataset: Path, output: Path, limit: int = 0, components: int = 16,
        clusters: int = 5, min_visibility: float = 0.4):
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise SystemExit("Install dependencies: python -m pip install -r Pose_Embeddings/requirements.txt") from exc
    if not hasattr(mp, "solutions"):
        raise SystemExit("This script requires mediapipe<0.10.21 (legacy mp.solutions.pose API). See requirements.txt")

    files = find_images(dataset)
    if limit > 0:
        files = files[:limit]
    if not files:
        raise SystemExit("No original images found. Check the dataset path and file extensions.")
    output.mkdir(parents=True, exist_ok=True)
    names, vectors, visibility_scores = [], [], []
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                min_detection_confidence=0.5) as pose_model:
        for i, file in enumerate(files, start=1):
            result = extract_pose(file, pose_model)
            if result is None:
                print(f"[{i}/{len(files)}] No pose: {file.name}")
                continue
            xy, visibility = result
            mean_visibility = float(visibility.mean())
            if mean_visibility < min_visibility:
                print(f"[{i}/{len(files)}] Low visibility ({mean_visibility:.2f}): {file.name}")
                continue
            norm_xy = normalize_keypoints(xy)
            vectors.append(norm_xy.flatten())  # 33 joints x 2 coords = 66 values
            names.append(str(file.relative_to(dataset)) if dataset.is_dir() else file.name)
            visibility_scores.append(mean_visibility)
            print(f"[{i}/{len(files)}] Extracted: {file.name}")

    if not vectors:
        raise SystemExit("No usable poses detected. Try images with a clearly visible person or lower --min-visibility.")

    X = np.stack(vectors).astype(np.float32)
    save_csv(output / "keypoints_66d.csv",
             ["image", "mean_visibility"] + [f"joint_{j}_{axis}" for j in range(33) for axis in ("x", "y")],
             [[names[i], visibility_scores[i], *X[i].tolist()] for i in range(len(names))])

    # PCA requires at least two samples; number of components cannot exceed sample count or feature count.
    if len(X) >= 2:
        n_components = min(components, len(X), X.shape[1])
        embeddings = PCA(n_components=n_components).fit_transform(X).astype(np.float32)
        method = f"PCA_{n_components}d"
    else:
        embeddings = X.copy()
        method = "normalized_keypoints_66d (PCA requires >=2 images)"
    save_csv(output / "embeddings.csv",
             ["image"] + [f"embedding_{i}" for i in range(embeddings.shape[1])],
             [[names[i], *embeddings[i].tolist()] for i in range(len(names))])

    labels = np.full(len(X), -1, dtype=np.int32)
    if len(X) >= 2 and clusters >= 2:
        n_clusters = min(clusters, len(X))
        labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(embeddings)
    save_csv(output / "clusters.csv", ["image", "cluster"],
             [[names[i], int(labels[i])] for i in range(len(names))])
    np.savez_compressed(output / "pose_data.npz", images=np.array(names), keypoints=X,
                        embeddings=embeddings, cluster_labels=labels)
    print(f"\nProcessed {len(files)} image(s); extracted {len(X)} pose(s).")
    print(f"Embedding method: {method}; saved to {output.resolve()}")
    print("Files: keypoints_66d.csv, embeddings.csv, clusters.csv, pose_data.npz")


def main():
    parser = argparse.ArgumentParser(description="MediaPipe 33-keypoint extraction + PCA pose embeddings")
    parser.add_argument("dataset", type=Path, help="Folder of original pose images (recursive), or a single image")
    parser.add_argument("--output", type=Path, default=Path("Pose_Embeddings/output"))
    parser.add_argument("--limit", type=int, default=0, help="Max images to inspect (0 = all)")
    parser.add_argument("--components", type=int, default=16, help="Target PCA embedding dimensions")
    parser.add_argument("--clusters", type=int, default=5, help="Target KMeans clusters")
    parser.add_argument("--min-visibility", type=float, default=0.4)
    args = parser.parse_args()
    run(args.dataset, args.output, args.limit, args.components, args.clusters, args.min_visibility)


if __name__ == "__main__":
    main()
