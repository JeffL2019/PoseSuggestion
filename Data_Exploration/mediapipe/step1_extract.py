"""Step 1: stream every photo from Hugging Face and find its pose with MediaPipe.

Photos arrive in batches from the InstaPose zip shards, one shard at a time.
Landmarks are saved per shard, so a rerun skips shards that are already done.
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
WORKERS = 4      # MediaPipe processes running side by side

_landmarker = None


def extract(out_root):
    """Find the pose in every photo and save the landmarks shard by shard."""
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
                # The loader still downloads finished shards; their photos are
                # just skipped here.
                todo = [i for i, p in enumerate(batch["part"]) if p not in done]
                found = pool.map(_detect, [np.asarray(batch["image"][i]) for i in todo])

                for i, lm in zip(todo, found):
                    # Shards arrive in order, so a new part means the last one is finished.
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

    # Totals across every shard.
    total = detected = 0
    for p in PARTS:
        index = pd.read_parquet(od / f"{p}_index.parquet")
        total += len(index)
        detected += (index.status == "ok").sum()
    print(f"\ntotal: {total} photos, {detected} with a pose")


def _start_worker():
    """Each worker process loads its own copy of the MediaPipe model."""
    global _landmarker
    from mediapipe.tasks.python import BaseOptions, vision
    # CPU delegate: the GPU path crashes on Apple Silicon.
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH),
                                 delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1)
    _landmarker = vision.PoseLandmarker.create_from_options(options)


def _detect(pixels):
    """The 33 landmarks (x, y, z, visibility) in one photo, or None if no pose."""
    result = _landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
    if not result.pose_landmarks:
        return None
    return np.array([[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks[0]],
                    dtype=np.float32)


def _save(od, part, names, landmarks):
    """Write one shard's landmarks and an index of which photos had a pose."""
    status = ["ok" if lm is not None else "no_pose" for lm in landmarks]
    stacked = np.stack([lm if lm is not None else np.zeros((33, 4), np.float32)
                        for lm in landmarks])
    np.save(od / f"{part}_landmarks.npy", stacked)
    # Index written last: a shard only counts as done once both files exist.
    pd.DataFrame({"filename": names, "status": status}).to_parquet(
        od / f"{part}_index.parquet", index=False)
    print(f"{part}: {len(names)} photos, {status.count('ok')} with a pose")
