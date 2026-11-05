"""
Step 2: Turn the raw landmarks into 44-number pose vectors that can be compared.

Raw coordinates also record where the person stood and how far away the camera was,
which has nothing to do with the pose. Three steps remove that: move the hips to the
origin, scale the torso to length 1, and rotate the spine upright.

Results:
    out_root/extracted/poses_X.npy          (N, 44) pose vectors
    out_root/extracted/poses_index.parquet  Photo name, zip, knee drop, posture, orientation
"""
import numpy as np
import pandas as pd

from common import MP, NAMES, PARTS, POSTURE_THRESHOLD, knee_drop, out_dir, xy


def normalize(out_root):
    """
    Combine all zips, normalize the poses, and save them.

    Args:
        out_root (str): The output folder.
    """
    od = out_dir(out_root)

    # Stack the landmarks from all 10 zips into one array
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

    # Keep only the photos where MediaPipe found a person
    found = (index.status == "ok").values
    landmarks = landmarks[found]
    index = index[found].reset_index(drop=True)
    print(f"{len(index)} with a pose detected")

    # Keep x and y only. MediaPipe's z is a depth estimate and is not needed
    points = normalize_poses(landmarks[:, :, :2])

    # Drop the face points and flatten each pose to 44 numbers
    keep = [MP[n] for n in NAMES]
    X = points[:, keep, :].reshape(len(points), -1).astype(np.float32)

    # Sanity check: every shoulder midpoint should now be at (0, -1)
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
    """
    Center on the hips, scale by torso length, and rotate the spine upright.

    Args:
        points (np.ndarray): (N, 33, 2) raw x, y landmarks.

    Returns:
        np.ndarray: (N, 33, 2) normalized landmarks.
    """
    hips = points[:, [MP["L_hip"], MP["R_hip"]], :].mean(axis=1)
    shoulders = points[:, [MP["L_sho"], MP["R_sho"]], :].mean(axis=1)

    centred = points - hips[:, None, :]

    torso = np.linalg.norm(shoulders - hips, axis=1)
    scaled = centred / torso[:, None, None]

    # Angle of the hip-to-shoulder line. Image y grows downward, hence the minus sign
    spine = shoulders - hips
    angle = np.arctan2(spine[:, 0], -spine[:, 1])
    cos = np.cos(-angle)[:, None]
    sin = np.sin(-angle)[:, None]

    x, y = scaled[:, :, 0], scaled[:, :, 1]
    return np.stack([x * cos - y * sin, x * sin + y * cos], axis=2)
