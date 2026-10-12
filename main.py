#!/usr/bin/env python3
"""Runs the six exploration steps in order.

    python main.py "/Volumes/T7 Shield/274k"        # k=12
    python main.py "/Volumes/T7 Shield/274k" 8      # k=8
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "Data_Exploration"))

from step1_check import check
from step2_normalize import normalize
from step3_sweep import sweep
from step4_cluster import cluster
from step5_plot import plot
from step6_diagnose import diagnose


def run(data_root=None, k=12):
    """Run all six steps. data_root is the folder holding the image parts."""
    if data_root is None:
        print('Give the data path, e.g. run("/Volumes/T7 Shield/274k")')
        return

    print("\n===== step 1: check =====")
    check(data_root)

    print("\n===== step 2: normalize =====")
    normalize(data_root)

    print("\n===== step 3: sweep =====")
    sweep(data_root)

    print("\n===== step 4: cluster =====")
    cluster(data_root, k)

    print("\n===== step 5: plot =====")
    plot(data_root)

    print("\n===== step 6: diagnose =====")
    diagnose(data_root)

    print("\nDone. Figures are in Data_Exploration/figures/")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    run(path, k)
