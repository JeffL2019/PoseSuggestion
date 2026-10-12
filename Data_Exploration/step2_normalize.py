"""Step 2 — turn raw landmarks into comparable 44-number pose vectors.

Raw coordinates say where the subject stood and how close the camera was.
Neither describes the pose, so three moves strip them out: put the hips at the
origin, scale the torso to 1, and rotate the spine upright.
"""
import numpy as np
import pandas as pd

from common import MP, NAMES, PARTS, POSTURE_THRESHOLD, knee_drop, out_dir, xy


def normalize(data_root):
    """Merge every part, normalize the poses, and save the result."""
    od = out_dir(data_root)

    # Stack all 10 parts into one array.
    landmarks, index = [], []
    for part in PARTS:
        npy = od / f"{part}_landmarks.npy"
        if not npy.exists():
            continue
        rows = pd.read_parquet(od / f"{part}_index.parquet")
        rows["part"] = part
        landmarks.append(np.load(npy))
        index.append(rows)

    landmarks = np.concatenate(landmarks)
    index = pd.concat(index, ignore_index=True)
    print(f"{len(index)} images")

    # Keep only the images where MediaPipe actually found someone.
    found = (index.status == "ok").values
    landmarks = landmarks[found]
    index = index[found].reset_index(drop=True)
    print(f"{len(index)} with a pose detected")

    # x and y only. MediaPipe's z is guessed depth and too noisy to use.
    points = normalize_poses(landmarks[:, :, :2])

    # Drop the face landmarks and flatten each pose to 44 numbers.
    keep = [MP[n] for n in NAMES]
    X = points[:, keep, :].reshape(len(points), -1).astype(np.float32)

    # Every shoulder midpoint should now sit at exactly (0, -1).
    shoulders = points[:, [MP["L_sho"], MP["R_sho"]], :].mean(axis=1)
    print(f"check: shoulder midpoint off by at most "
          f"{np.abs(shoulders - [0, -1]).max():.1e}")

    index["knee_drop"] = knee_drop(X)
    index["posture"] = np.where(knee_drop(X) > POSTURE_THRESHOLD, "upright", "low")
    index["orientation"] = xy(X, "L_sho")[0] - xy(X, "R_sho")[0]

    np.save(od / "poses_X.npy", X)
    index.to_parquet(od / "poses_index.parquet", index=False)
    print(f"saved poses_X.npy {X.shape}")
    print(index.posture.value_counts().to_string())


def normalize_poses(points):
    """Centre on the hips, scale by torso length, rotate upright."""
    hips = points[:, [MP["L_hip"], MP["R_hip"]], :].mean(axis=1)
    shoulders = points[:, [MP["L_sho"], MP["R_sho"]], :].mean(axis=1)

    centred = points - hips[:, None, :]

    torso = np.linalg.norm(shoulders - hips, axis=1)
    scaled = centred / torso[:, None, None]

    # Angle of the hip-to-shoulder line. Image y grows downward, hence the
    # minus sign on the second argument.
    spine = shoulders - hips
    angle = np.arctan2(spine[:, 0], -spine[:, 1])
    cos = np.cos(-angle)[:, None]
    sin = np.sin(-angle)[:, None]

    x, y = scaled[:, :, 0], scaled[:, :, 1]
    return np.stack([x * cos - y * sin, x * sin + y * cos], axis=2)
