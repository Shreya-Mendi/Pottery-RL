"""Pot with the ring model (ring.py) in place of MuJoCo: the same scripted moves, outlines and base rule, thousands of times faster."""
import time

import numpy as np

from . import ring
from .pot import HOLE, Pot

U = np.linspace(0, 1, 61)


class RingPot(Pot):
    """W holds one wall section (one angle) with ring.K levels. A pull that the collapse rule rejects ends the move, as an inverted mesh does in Pot."""
    model = None

    def __init__(self, *a, n_theta=None, **k):
        super().__init__(*a, n_theta=1, **k); self.put(self.section())
        if RingPot.model is None:
            RingPot.model = ring.load()

    def section(self):
        """The wall section, (inner/outer, levels, [r, z]), in m."""
        return np.stack([np.hypot(self.W[0, ..., 0], self.W[0, ..., 1]), self.W[0, ..., 2]], -1)

    def put(self, p):
        p = ring.resample(p[None])[0]; self.W = np.stack([p[..., 0], np.zeros(p.shape[:2]), p[..., 1]], -1)[None]

    def held(self, p):
        """Clay in a section with its floor, m3: the area inside its edge, turned around the axis."""
        e = np.vstack([[HOLE, 0], p[1], p[0, :0:-1], [HOLE, self.floor], [HOLE, 0]]); r, z = e.T
        return np.pi * float((np.diff(z) * (r[1:] ** 2 + r[1:] * r[:-1] + r[:-1] ** 2) / 3).sum())

    def narrow_foot(self):
        """Pot.narrow_foot on one section."""
        p = self.section(); v = self.held(p); cut = max(p[1, 0, 0] - p[1, 1, 0], 0); p[1, 0, 0] -= cut; p[0, 0, 0] = max(p[0, 0, 0] - cut, 1.6 * HOLE); inner = p[0, 1:, 0].copy(); lo, hi = 0.0, .01
        for _ in range(25):
            mid = (lo + hi) / 2; p[0, 1:, 0] = np.maximum(inner - mid, 1.6 * HOLE); lo, hi = (mid, hi) if self.held(p) < v else (lo, mid)
        p[0, 1:, 0] = np.maximum(inner - hi, 1.6 * HOLE); self.W[0, ..., 0] = p[..., 0]
        return float(cut)

    def trace(self, r, h, speed=None, gap=1.0, shift=0.0, low=None):
        t = time.perf_counter(); w = self.model; n = np.linspace(0, 1, len(r))
        P, z = ring.pull(ring.resample(self.section()[None]), np.interp(U, n, r + shift)[None], gap * self.wall(r, h, U * h)[None], np.array([h]), np.array([self.floor]), np.array([np.nan if low is None else low]), w["c"], w["fix"])
        self.risk = float(ring.falls(w["fall"], z)[0]); self.put(P[0]); self.steps += 1; self.wall_s += time.perf_counter() - t
        return self.risk <= 0
