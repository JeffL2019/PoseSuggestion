"""
Finds the pose in each photo with MediaPipe and turns it into a 44-number pose vector.

Uses the same steps as data exploration (steps 1 and 2): MediaPipe finds 33 landmarks,
the 11 face points are dropped, and each pose is normalized so it doesn't depend on
where the person stood or how far away the camera was.
"""
import urllib.request
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# MediaPipe's pose model. Downloaded here the first time
MODEL_PATH = ROOT / "data" / "models" / "pose_landmarker_heavy.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task")

POSE_DIM = 44

# The 22 landmarks we keep, in order. The 11 face points (eyes, mouth) are dropped
NAMES = ["nose", "L_ear", "R_ear",
         "L_sho", "R_sho", "L_elb", "R_elb", "L_wri", "R_wri",
         "L_idx", "R_idx", "L_thm", "R_thm",
         "L_hip", "R_hip", "L_knee", "R_knee", "L_ank", "R_ank",
         "L_heel", "R_heel", "L_foot"]

# Position of each landmark in MediaPipe's list of 33
MP = {"nose": 0, "L_ear": 7, "R_ear": 8, "L_sho": 11, "R_sho": 12,
      "L_elb": 13, "R_elb": 14, "L_wri": 15, "R_wri": 16, "L_idx": 19,
      "R_idx": 20, "L_thm": 21, "R_thm": 22, "L_hip": 23, "R_hip": 24,
      "L_knee": 25, "R_knee": 26, "L_ank": 27, "R_ank": 28, "L_heel": 29,
      "R_heel": 30, "L_foot": 31}

_landmarker = None


def _start_worker(model_path):
    """Load a copy of the MediaPipe model in each worker process."""
    global _landmarker
    from mediapipe.tasks.python import BaseOptions, vision
    # Run on the CPU because the GPU option crashes on Apple Silicon
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path,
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
        np.ndarray: (33, 2) landmark x and y, or None if no pose was found.
    """
    import mediapipe as mp   # loaded here so other files can import NAMES without MediaPipe
    result = _landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
    if not result.pose_landmarks:
        return None
    return np.array([[p.x, p.y] for p in result.pose_landmarks[0]], dtype=np.float32)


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


class PoseExtractor:
    """
    Turns photos into 44-number pose vectors.

    MediaPipe runs on the CPU in several processes at once. start() hands a batch to those
    processes and returns right away, so other work (like masking on the GPU) can run while
    they work. finish() waits for the result.
    """

    def __init__(self, workers=4):
        """
        Args:
            workers (int): MediaPipe processes running at the same time. Default 4.
        """
        if not MODEL_PATH.exists():
            print("downloading the MediaPipe pose model")
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        self._pool = get_context("spawn").Pool(
            workers, initializer=_start_worker, initargs=(str(MODEL_PATH),))

    def start(self, images):
        """
        Start finding the poses in a batch of photos.

        Args:
            images (list[Image.Image]): RGB photos.

        Returns:
            AsyncResult: Pass this to finish() to get the poses.
        """
        return self._pool.map_async(_detect, [np.asarray(image) for image in images])

    def finish(self, job):
        """
        Wait for a batch started with start() and normalize its poses.

        Args:
            job (AsyncResult): What start() returned.

        Returns:
            list: One 44-number pose vector per photo, or None where no pose was found.
        """
        found = job.get()
        vectors = [None] * len(found)
        rows = [i for i, landmarks in enumerate(found) if landmarks is not None]
        if rows:
            points = normalize_poses(np.stack([found[i] for i in rows]))
            keep = [MP[n] for n in NAMES]
            flat = points[:, keep, :].reshape(len(rows), -1).astype(np.float32)
            for j, i in enumerate(rows):
                vectors[i] = flat[j]
        return vectors

    def close(self):
        """Shut down the worker processes."""
        self._pool.close()
        self._pool.join()
