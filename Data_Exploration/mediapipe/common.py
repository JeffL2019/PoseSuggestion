"""Things more than one step needs: the landmark layout, loading, drawing,
and pulling example photos back out of the Hugging Face shards."""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from instapose_zip_dataset import REPO_ID, REPO_TYPE

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"

# MediaPipe's pose model. Step 1 downloads it here the first time.
MODEL_PATH = HERE / "pose_landmarker_heavy.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task")

# The 10 zip shards on Hugging Face.
PARTS = [f"instapose_img_247k_part_{i:02d}" for i in range(1, 11)]

# Example photos in the figures all come from this one shard, so drawing them
# downloads one 370 MB zip instead of all ten.
PHOTO_PART = "instapose_img_247k_part_01"

# The 22 landmarks we keep, in order. MediaPipe gives 33; the 11 face points
# it also returns describe a face, not a pose, so they are dropped.
NAMES = ["nose", "L_ear", "R_ear",
         "L_sho", "R_sho", "L_elb", "R_elb", "L_wri", "R_wri",
         "L_idx", "R_idx", "L_thm", "R_thm",
         "L_hip", "R_hip", "L_knee", "R_knee", "L_ank", "R_ank",
         "L_heel", "R_heel", "L_foot"]

# Where each one sits among MediaPipe's 33.
MP = {"nose": 0, "L_ear": 7, "R_ear": 8, "L_sho": 11, "R_sho": 12,
      "L_elb": 13, "R_elb": 14, "L_wri": 15, "R_wri": 16, "L_idx": 19,
      "R_idx": 20, "L_thm": 21, "R_thm": 22, "L_hip": 23, "R_hip": 24,
      "L_knee": 25, "R_knee": 26, "L_ank": 27, "R_ank": 28, "L_heel": 29,
      "R_heel": 30, "L_foot": 31}

# Where each one sits in the flat 44-number pose vector.
COL = {name: i for i, name in enumerate(NAMES)}

# Which landmarks to join with a line when drawing a skeleton.
BONES = [("L_sho", "R_sho"), ("L_sho", "L_elb"), ("L_elb", "L_wri"),
         ("R_sho", "R_elb"), ("R_elb", "R_wri"), ("L_sho", "L_hip"),
         ("R_sho", "R_hip"), ("L_hip", "R_hip"), ("L_hip", "L_knee"),
         ("L_knee", "L_ank"), ("R_hip", "R_knee"), ("R_knee", "R_ank")]

# Knees more than this far below the hips count as standing.
POSTURE_THRESHOLD = 0.65


def out_dir(out_root):
    """Where the landmark and pose files go, inside the output folder."""
    return Path(out_root) / "extracted"


def load_poses(out_root):
    """Read what step 2 wrote: the (N, 44) pose matrix and its index table."""
    od = out_dir(out_root)
    return np.load(od / "poses_X.npy"), pd.read_parquet(od / "poses_index.parquet")


def xy(X, name):
    """The x and y columns of one landmark, out of the (N, 44) matrix."""
    j = COL[name] * 2
    return X[:, j], X[:, j + 1]


def knee_drop(X):
    """How far below the hips the knees sit, in torso lengths."""
    return (xy(X, "L_knee")[1] + xy(X, "R_knee")[1]) / 2


def photos(out_root, part, filenames):
    """Load the named photos from one shard, keyed by filename.

    The shard is downloaded once into the output folder and reused after that.
    """
    path = hf_hub_download(REPO_ID, f"{part}.zip", repo_type=REPO_TYPE,
                           cache_dir=Path(out_root) / "hf_cache")
    with zipfile.ZipFile(path) as archive:
        members = {Path(m).name: m for m in archive.namelist()}
        images = {}
        for name in filenames:
            with archive.open(members[name]) as raw:
                images[name] = Image.open(raw).convert("RGB")
    return images


def draw_pose(ax, vec):
    """Draw one 44-number pose vector as a skeleton."""
    def p(name):
        j = COL[name] * 2
        return vec[j], vec[j + 1]

    for a, b in BONES:
        xa, ya = p(a)
        xb, yb = p(b)
        ax.plot([xa, xb], [-ya, -yb], "-", lw=2.4, color="#222")

    nx, ny = p("nose")
    sx = (p("L_sho")[0] + p("R_sho")[0]) / 2
    sy = (p("L_sho")[1] + p("R_sho")[1]) / 2
    ax.plot([nx, sx], [-ny, -sy], "-", lw=1.5, color="#999")
    ax.scatter([nx], [-ny], s=80, color="#999")
    ax.set_aspect("equal")
    ax.axis("off")


def save_fig(fig, name):
    """Save a figure into Data_Exploration/figures."""
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=130, bbox_inches="tight", facecolor="white")
    print(f"wrote figures/{name}")
