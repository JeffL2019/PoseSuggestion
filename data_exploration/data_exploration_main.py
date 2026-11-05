#!/usr/bin/env python3
"""
Runs the six data exploration steps in order.

Photos stream from the Hugging Face dataset (JeffL2019/D2KPoseDataset), so no local
copy is needed. Everything the steps save goes in the output folder you give.

Usage (from the repository root):
    python data_exploration/data_exploration_main.py data        # 12 clusters
    python data_exploration/data_exploration_main.py data 8      # 8 clusters

Results:
    data/extracted/                     Landmarks, pose vectors, and cluster labels
    data_exploration/mediapipe/figures/ The figures
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "mediapipe"))
sys.path.insert(0, str(ROOT / "src"))    # the Hugging Face loader

from step1_extract import extract
from step2_normalize import normalize
from step3_sweep import sweep
from step4_cluster import cluster
from step5_plot import plot
from step6_diagnose import diagnose


def run(out_root=None, k=12):
    """
    Run all six steps.

    Args:
        out_root (str): Folder where results are saved, e.g. "data".
        k (int): Number of clusters for step 4. Default 12.
    """
    if out_root is None:
        print('Give an output folder, e.g. run("data")')
        return

    print("\n===== step 1: extract =====")
    extract(out_root)

    print("\n===== step 2: normalize =====")
    normalize(out_root)

    print("\n===== step 3: sweep =====")
    sweep(out_root)

    print("\n===== step 4: cluster =====")
    cluster(out_root, k)

    print("\n===== step 5: plot =====")
    plot(out_root)

    print("\n===== step 6: diagnose =====")
    diagnose(out_root)

    print("\nDone. Figures are in data_exploration/mediapipe/figures/")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    run(path, k)
