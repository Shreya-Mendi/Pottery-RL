"""Throw-Bench: outer clay outlines as radius-at-height, one row per outline. Lengths in cm, times in s.

`r_cm` holds 51 radii at equal height steps from the wheel (0) to the rim (height_cm), the source's own sampling.
Only the OUTER surface was recorded, so wall thickness is not in this data.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[2] / "data/processed/throw_bench.parquet"
N_LEVELS = 51


def outer_radius(outline):
    """Closed outline (n, 2) -> (radii, height). Takes |x| because some outlines were traced the other way round."""
    up = np.flatnonzero(np.diff(outline[:, 1]) > 1e-9)
    side = outline[up[0]:up[-1] + 2]
    if len(side) != N_LEVELS:
        raise ValueError(f"expected {N_LEVELS} side points, got {len(side)}")
    return np.abs(side[:, 0]), float(side[-1, 1])


def outer_volume(r, height):
    """Volume enclosed by the outer surface, cm3 (clay plus the hollow inside)."""
    return float(np.trapezoid(np.pi * np.asarray(r) ** 2, np.linspace(0, height, len(r))))


def load(split=None, path=PATH):
    df = pd.read_parquet(path)
    return df if split is None else df[df.split == split].reset_index(drop=True)


def moves(df):
    """Task 1: one row per shaping move, outline k -> outline k+1 (columns *_from, *_to)."""
    d = df.sort_values(["throw_id", "step"]); same = d.throw_id.values[:-1] == d.throw_id.values[1:]
    a, b = d.iloc[:-1][same].reset_index(drop=True), d.iloc[1:][same].reset_index(drop=True)
    out = a[["throw_id", "potter", "community", "shape", "clay_kg", "trial", "split", "step"]].copy()
    for c in ("r_cm", "height_cm", "time_s"):
        out[c + "_from"], out[c + "_to"] = a[c], b[c]
    return out


def throws(df):
    """Task 2: one row per throw, first outline -> final outline."""
    d = df.sort_values(["throw_id", "step"]); g = d.groupby("throw_id", sort=True)
    a, b = g.head(1).reset_index(drop=True), g.tail(1).reset_index(drop=True)
    out = a[["throw_id", "potter", "community", "shape", "clay_kg", "trial", "split", "n_steps", "start_suspect"]].copy()
    for c in ("r_cm", "height_cm"):
        out[c + "_from"], out[c + "_to"] = a[c], b[c]
    out["duration_s"] = b.time_s
    return out
