"""
Checks the pose guidance against real photos.

Draws library photos next to their skeletons and the description describe_pose() gives,
a few pairs of photos with the steps correct_pose() gives to get from one to the other,
and example photos for each body state so every category in the reference table can be checked.
The photos all come from one zip (instapose_img_247k_part_01), so only that file is downloaded.

Usage (from the repository root):
    python evaluation/pose_guidance/check_descriptions.py

Needs data/library/poses.npz (from src/build_library.py).

Results:
    evaluation/pose_guidance/results/descriptions.png    Photos, skeletons, and descriptions
    evaluation/pose_guidance/results/corrections.png     Pairs of photos and the steps between them
    evaluation/pose_guidance/results/states.png          Example photos for each body state
"""
import sys
import textwrap
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from instapose_zip_dataset import REPO_ID, REPO_TYPE
from pose_guidance import COL, correct_pose, describe_pose, pose_states
from pose_library import PoseLibrary

PART = "instapose_img_247k_part_01"
EXAMPLES = 12      # photos in the descriptions figure, half standing and half low
PAIRS = 4          # photo pairs in the corrections figure
PER_STATE = 5      # photos per row in the states figure

# Rows of the states figure: (label, state key, value)
STATE_ROWS = [("seated", "body", "seated"), ("knees up", "body", "knees_up"),
              ("left knee relaxed", "legs", "relaxed"), ("feet crossed", "feet", "crossed"),
              ("legs crossed", "feet", "legs_crossed"), ("arms folded", "arms", "folded"),
              ("left hand on hip", "left_hand", "hip"), ("left hand at chest", "left_hand", "chest"),
              ("left arm out", "left_hand", "out"), ("left hand at face", "left_hand", "face"),
              ("left hand in hair", "left_hand", "hair"), ("left hand on knee", "left_hand", "knee"),
              ("left hand in lap", "left_hand", "lap"), ("head tilted", "head_tilt", "left")]
RESULTS = HERE / "results"

BONES = [("L_sho", "R_sho"), ("L_sho", "L_elb"), ("L_elb", "L_wri"), ("R_sho", "R_elb"),
         ("R_elb", "R_wri"), ("L_sho", "L_hip"), ("R_sho", "R_hip"), ("L_hip", "R_hip"),
         ("L_hip", "L_knee"), ("L_knee", "L_ank"), ("R_hip", "R_knee"), ("R_knee", "R_ank")]


def load_photos(names):
    """Load the named photos from the zip, which is downloaded once into data/hf_cache."""
    path = hf_hub_download(REPO_ID, f"{PART}.zip", repo_type=REPO_TYPE,
                           cache_dir=ROOT / "data" / "hf_cache")
    with zipfile.ZipFile(path) as archive:
        members = {Path(m).name: m for m in archive.namelist()}
        return {n: Image.open(archive.open(members[n])).convert("RGB") for n in names}


def draw_skeleton(ax, pose):
    """Draw one pose as a stick figure. The person's left side is drawn in blue."""
    for a, b in BONES:
        (xa, ya), (xb, yb) = pose[COL[a] * 2:COL[a] * 2 + 2], pose[COL[b] * 2:COL[b] * 2 + 2]
        color = "#2a78d6" if a.startswith("L") and b.startswith("L") else "#222"
        ax.plot([xa, xb], [-ya, -yb], "-", lw=2.2, color=color)
    nose = pose[COL["nose"] * 2:COL["nose"] * 2 + 2]
    ax.scatter([nose[0]], [-nose[1]], s=40, color="#999")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-2.8, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    library = PoseLibrary(ROOT / "data" / "library" / "poses.npz")
    in_part = np.where(library.parts == PART)[0]
    rng = np.random.default_rng(0)

    # Half standing and half low, so both kinds of description show up
    standing = [i for i in in_part if pose_states(library.poses[i])["body"] == "standing"]
    low = [i for i in in_part if pose_states(library.poses[i])["body"] != "standing"]
    picks = list(rng.choice(standing, EXAMPLES // 2, replace=False)) + \
        list(rng.choice(low, EXAMPLES // 2, replace=False))
    pairs = rng.choice(in_part, (PAIRS, 2), replace=False)
    states = {i: pose_states(library.poses[i]) for i in in_part}
    state_picks = []
    for _label, key, value in STATE_ROWS:
        matches = [i for i in in_part if states[i][key] == value
                   and (key != "legs" or states[i]["legs_side"] == "left")]
        state_picks.append(list(rng.choice(matches, min(PER_STATE, len(matches)), replace=False)))
    wanted = list(picks) + list(pairs.ravel()) + [i for row in state_picks for i in row]
    photos = load_photos({str(library.names[i]) for i in wanted})
    RESULTS.mkdir(exist_ok=True)

    # Each example: photo, skeleton, and the generated description
    fig, axes = plt.subplots(EXAMPLES // 2, 6, figsize=(16, 3.2 * EXAMPLES // 2),
                             gridspec_kw={"width_ratios": [1, 0.8, 1.6] * 2})
    for n, i in enumerate(picks):
        row, col = n % (EXAMPLES // 2), 3 * (n // (EXAMPLES // 2))
        axes[row, col].imshow(photos[str(library.names[i])])
        axes[row, col].axis("off")
        draw_skeleton(axes[row, col + 1], library.poses[i])
        axes[row, col + 2].axis("off")
        axes[row, col + 2].text(0, 0.5, textwrap.fill(describe_pose(library.poses[i]), 34),
                                va="center", fontsize=9.5)
    fig.suptitle("describe_pose() on library photos (blue = the person's left side)")
    fig.tight_layout()
    fig.savefig(RESULTS / "descriptions.png", dpi=130, facecolor="white")
    print(f"wrote {RESULTS / 'descriptions.png'}")

    # Each pair: the current photo, the target photo, and the steps between them
    fig, axes = plt.subplots(PAIRS, 3, figsize=(10, 3.2 * PAIRS),
                             gridspec_kw={"width_ratios": [1, 1, 1.8]})
    for row, (now, goal) in enumerate(pairs):
        for col, i in enumerate((now, goal)):
            axes[row, col].imshow(photos[str(library.names[i])])
            axes[row, col].axis("off")
            axes[row, col].set_title("current" if col == 0 else "target", fontsize=10)
        steps = correct_pose(library.poses[now], library.poses[goal])
        axes[row, 2].axis("off")
        axes[row, 2].text(0, 0.5, "\n".join(f"{k}. {s}" for k, s in enumerate(steps, 1)),
                          va="center", fontsize=10)
    fig.suptitle("correct_pose(): steps from the current pose to the target pose")
    fig.tight_layout()
    fig.savefig(RESULTS / "corrections.png", dpi=130, facecolor="white")
    print(f"wrote {RESULTS / 'corrections.png'}")

    # One row per body state, so each category can be checked against real photos.
    # The person's left hand is on the right side of the photo when they face the camera
    fig, axes = plt.subplots(len(STATE_ROWS), PER_STATE, figsize=(1.9 * PER_STATE, 2.2 * len(STATE_ROWS)))
    for row, ((label, _key, _value), chosen) in enumerate(zip(STATE_ROWS, state_picks)):
        for col in range(PER_STATE):
            axes[row, col].axis("off")
            if col < len(chosen):
                axes[row, col].imshow(photos[str(library.names[chosen[col]])])
        axes[row, 0].set_title(label, fontsize=10, loc="left")
    fig.suptitle("Example photos for each body state (the person's left is on the right of the photo)")
    fig.tight_layout()
    fig.savefig(RESULTS / "states.png", dpi=110, facecolor="white")
    print(f"wrote {RESULTS / 'states.png'}")


if __name__ == "__main__":
    main()
