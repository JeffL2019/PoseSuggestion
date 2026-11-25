"""
Draw the mean pose-difference curve from curve.csv.

The evaluation script writes the curve. This script only reads it.

Usage (from the repository root):
    python evaluation/pose_retrieval/plot_neighbor_pool_mean.py --curve data/neighbor_pool_mean/curve.csv --output data/neighbor_pool_mean/neighbor_mean_by_pool.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NEIGHBOR_COLOR = "#08519c"
RANDOM_COLOR = "#737373"


def plot(curve_path, figure_path):
    """
    Draw the neighbor mean, the random-photo line, and both intervals.

    Args:
        curve_path (str | Path): curve.csv from evaluate_neighbor_pool_mean.
        figure_path (str | Path): Where to write the PNG.

    Returns:
        Path: The written figure.
    """
    rows = _read_curve(Path(curve_path))
    pool_size = [row["pool_size"] for row in rows]
    neighbor = [row["neighbor_mean"] for row in rows]
    neighbor_low = [row["neighbor_ci95_low"] for row in rows]
    neighbor_high = [row["neighbor_ci95_high"] for row in rows]
    random_mean = rows[0]["random_photo_mean"]
    random_low = rows[0]["random_photo_ci95_low"]
    random_high = rows[0]["random_photo_ci95_high"]
    figure_path = Path(figure_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(figsize=(10, 5.6))
    axes.fill_between(
        pool_size,
        neighbor_low,
        neighbor_high,
        color=NEIGHBOR_COLOR,
        alpha=0.25,
        linewidth=0,
        label="95% CI, similar backgrounds",
        zorder=2,
    )
    axes.axhspan(
        random_low,
        random_high,
        color=RANDOM_COLOR,
        alpha=0.18,
        linewidth=0,
        label="95% CI, all other photos",
        zorder=1,
    )
    axes.plot(
        pool_size,
        neighbor,
        color=NEIGHBOR_COLOR,
        marker="o",
        linewidth=2,
        markersize=5,
        label="Similar backgrounds",
        zorder=3,
    )
    axes.axhline(
        random_mean,
        color=RANDOM_COLOR,
        linestyle="--",
        linewidth=1.6,
        label="All other photos",
        zorder=3,
    )
    axes.set_xscale("log")
    axes.set_xticks(pool_size)
    axes.set_xticklabels([str(int(size)) for size in pool_size])
    axes.minorticks_off()
    axes.set_xlim(pool_size[0] / 1.4, pool_size[-1] * 1.4)
    _set_ylim(axes, neighbor_low, neighbor_high, random_low, random_high)
    axes.set_title("Mean pose difference to scenes with similar backgrounds")
    axes.set_xlabel("Number of most similar scenes included")
    axes.set_ylabel("Mean squared joint distance (torso lengths\u00b2)")
    axes.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figure_path, dpi=160)
    plt.close(figure)
    return figure_path


def _read_curve(path):
    """One dict per pool size, with numeric fields."""
    numeric = (
        "pool_size",
        "neighbor_mean",
        "neighbor_ci95_low",
        "neighbor_ci95_high",
        "random_photo_mean",
        "random_photo_ci95_low",
        "random_photo_ci95_high",
    )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in {path}.")
    parsed = []
    for row in rows:
        parsed.append({field: float(row[field]) for field in numeric})
    return parsed


def _set_ylim(axes, neighbor_low, neighbor_high, random_low, random_high):
    """Leave a margin around the means and both intervals."""
    low = min(neighbor_low + [random_low])
    high = max(neighbor_high + [random_high])
    span = high - low
    if span == 0:
        span = abs(high) or 1.0
    pad = 0.12 * span
    axes.set_ylim(low - pad, high + pad)


def main(argv=None):
    """Draw the figure from a curve CSV."""
    args = _parse_args(argv)
    figure = plot(args.curve, args.output)
    print(f"Wrote {figure}")


def _parse_args(argv):
    """Read the curve path and the figure path."""
    parser = argparse.ArgumentParser(
        description="Plot mean pose difference by number of similar scenes."
    )
    parser.add_argument("--curve", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
