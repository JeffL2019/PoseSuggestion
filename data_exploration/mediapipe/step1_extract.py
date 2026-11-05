"""
Step 1: Find the pose in every photo with MediaPipe.

Photos stream from Hugging Face one zip at a time. The landmarks are saved per zip,
so a rerun skips zips that are already done.

Results:
    out_root/extracted/<zip>_landmarks.npy    33 landmarks (x, y, z, visibility) per photo
    out_root/extracted/<zip>_index.parquet    Photo names and whether a pose was found
"""
import time
import urllib.request
from multiprocessing import Pool

import mediapipe as mp
import numpy as np
import pandas as pd

from common import MODEL_PATH, MODEL_URL, PARTS, out_dir
from instapose_zip_dataset import instapose_zip_loader

BATCH = 64       # photos per batch from the loader
WORKERS = 4      # MediaPipe processes running at the same time

_landmarker = None


def extract(out_root):
    """
    Find the pose in every photo and save the landmarks zip by zip.

    Args:
        out_root (str): The output folder.
    """
    od = out_dir(out_root)
    od.mkdir(parents=True, exist_ok=True)
    done = {p for p in PARTS if (od / f"{p}_index.parquet").exists()}

    if len(done) < len(PARTS):
        if not MODEL_PATH.exists():
            print("downloading the MediaPipe pose model")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

        part, names, landmarks = None, [], []
        seen, start = 0, time.time()
        with Pool(WORKERS, initializer=_start_worker) as pool:
            for batch in instapose_zip_loader(batch_size=BATCH):
                # The loader still downloads zips that are already done, so skip their photos here
                todo = [i for i, p in enumerate(batch["part"]) if p not in done]
                found = pool.map(_detect, [np.asarray(batch["image"][i]) for i in todo])

                for i, lm in zip(todo, found):
                    # Zips arrive in order, so a new zip name means the last one is finished
                    if batch["part"][i] != part:
                        if part is not None:
                            _save(od, part, names, landmarks)
                        part, names, landmarks = batch["part"][i], [], []
                    names.append(batch["name"][i])
                    landmarks.append(lm)

                seen += len(todo)
                if todo and seen % (BATCH * 50) < len(todo):
                    print(f"   {seen} photos  {seen / (time.time() - start):.0f}/s")

        if part is not None:
            _save(od, part, names, landmarks)

    # Totals across every zip
    total = detected = 0
    for p in PARTS:
        index = pd.read_parquet(od / f"{p}_index.parquet")
        total += len(index)
        detected += (index.status == "ok").sum()
    print(f"\ntotal: {total} photos, {detected} with a pose")


def _start_worker():
    """Load a copy of the MediaPipe model in each worker process."""
    global _landmarker
    from mediapipe.tasks.python import BaseOptions, vision
    # Run on the CPU because the GPU option crashes on Apple Silicon
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH),
                                 delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1)
    _landmarker = vision.PoseLandmarker.create_from_options(options)


def _detect(pixels):
    """
    Find the pose in one photo.

    Args:
        pixels (np.ndarray): RGB photo.

    Returns:
        np.ndarray: (33, 4) landmarks as x, y, z, visibility, or None if no pose was found.
    """
    result = _landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
    if not result.pose_landmarks:
        return None
    return np.array([[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks[0]],
                    dtype=np.float32)


def _save(od, part, names, landmarks):
    """
    Save one zip's landmarks and a table of which photos had a pose.

    Args:
        od (Path): Folder to save in.
        part (str): Zip file name.
        names (list[str]): Photo names.
        landmarks (list): (33, 4) array per photo, or None if no pose was found.
    """
    status = ["ok" if lm is not None else "no_pose" for lm in landmarks]
    stacked = np.stack([lm if lm is not None else np.zeros((33, 4), np.float32)
                        for lm in landmarks])
    np.save(od / f"{part}_landmarks.npy", stacked)
    # Saved last, so a zip only counts as done once both files exist
    pd.DataFrame({"filename": names, "status": status}).to_parquet(
        od / f"{part}_index.parquet", index=False)
    print(f"{part}: {len(names)} photos, {status.count('ok')} with a pose")
