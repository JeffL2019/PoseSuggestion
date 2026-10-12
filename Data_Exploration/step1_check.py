"""Step 1 — confirm the extracted landmark files are all there and readable."""
import numpy as np
import pandas as pd

from common import PARTS, out_dir


def check(data_root):
    """Print how many images and detected poses each part holds."""
    od = out_dir(data_root)
    total = detected = 0

    for part in PARTS:
        npy = od / f"{part}_landmarks.npy"
        if not npy.exists():
            print(f"{part}: missing")
            continue

        landmarks = np.load(npy)
        index = pd.read_parquet(od / f"{part}_index.parquet")
        ok = (index.status == "ok").sum()
        total += len(index)
        detected += ok
        print(f"{part}: {len(landmarks)} images, {ok} detected")

    print(f"\ntotal: {total} images, {detected} detected")
