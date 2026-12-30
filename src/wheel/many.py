"""Many ring-model pots at once: what Pot and RingPot do one pot at a time, on arrays (B pots). Lengths in m, outlines as N radii at equal heights.

scripts/07_plan.py check compares it with RingPot, pull by pull and over whole scripted throws."""
import numpy as np

from . import ring, stress as S
from .pot import FINGER_R, HOLE

N, U, Q = 51, np.linspace(0, 1, 61), np.linspace(0, 1, 401)
PASSES, DR, THIN, GAP, LOW, TOL, STALL, CLIMB = 60, .004, .15, .9, .004, .0015, 2e-4, 5e-4      # the scripted robot's settings (Pot.pull, 03b_real_clay.py)


def interp(x, xp, fp):
    """np.interp row by row: x (B, n), xp (B, m) never falling, fp (B, m)."""
    m = xp.shape[1]; i = np.clip((xp[:, None, :] <= x[:, :, None]).sum(2) - 1, 0, m - 2); b = np.arange(len(x))[:, None]; d = xp[b, i + 1] - xp[b, i]
    f = np.where(d > 0, np.clip((x - xp[b, i]) / np.where(d > 0, d, 1), 0, 1), (x >= xp[b, i + 1]) * 1.0); return fp[b, i] * (1 - f) + fp[b, i + 1] * f


def at(u, y):
    """Rows y, given at equal spacing, read at the same fractions u for every row."""
    return ring.look(np.broadcast_to(u, (len(y), len(u))), y)


def outline_error(r1, h1, r2, h2, n=200):
    """pot.outline_error row by row."""
    q = np.linspace(0, 1, n); a, c, b, d = (x.astype("f4") for x in (at(q, r1), at(q, r2), q * h1[:, None], q * h2[:, None]))
    D = (a[:, :, None] - c[:, None]) ** 2 + (b[:, :, None] - d[:, None]) ** 2; return ((np.sqrt(D.min(2)).mean(1) + np.sqrt(D.min(1)).mean(1)) / 2).astype(float)


class Many:
    model = None

    def __init__(self, P, shape, kg):
        """P (B, inner/outer, levels, [r, z]): wall sections."""
        if Many.model is None:
            Many.model = ring.load()
        w = np.array([S.WALL[a, float(b)] for a, b in zip(shape, kg)]) / 1000
        self.P, self.floor, self.profile, self.volume = np.array(P, float), w[:, 0], w[:, 1:], np.asarray(kg, float) / S.RHO

    @classmethod
    def from_outlines(cls, r, h, shape, kg, cell=.012):
        """New pots from outlines r (B, N), h (B,), with the wall Pot gives them."""
        r, h = np.asarray(r, float), np.asarray(h, float); m = cls(np.zeros((len(h), 2, ring.K, 2)), shape, kg); W = m.wall(r, h)
        for i in range(len(h)):
            z = np.r_[0, np.linspace(m.floor[i], h[i], max(3, int(round((h[i] - m.floor[i]) / cell))) + 1)]; ro = np.interp(z, np.linspace(0, h[i], N), r[i])
            ri = np.maximum(ro - np.interp(z, Q * h[i], W[i]), 1.6 * HOLE); ri[0] = ri[1]; m.P[i] = ring.resample(np.stack([np.c_[ri, z], np.c_[ro, z]])[None])[0]
        return m

    @classmethod
    def from_pot(cls, p, shape, kg):
        """One MuJoCo pot (Pot), averaged around the wheel."""
        return cls(ring.resample(np.stack([np.hypot(p.W[..., 0], p.W[..., 1]).mean(0), p.W[..., 2].mean(0)], -1)[None]), [shape], [kg])

    def take(self, k):
        """A copy of pots k (indices, repeats allowed)."""
        m = Many.__new__(Many); m.P, m.floor, m.profile, m.volume = (np.array(x[k]) for x in (self.P, self.floor, self.profile, self.volume)); return m

    def put(self, k, other):
        self.P[k] = other.P

    def outline(self):
        o = self.P[:, 1]; H = o[..., 1].max(1); return interp(np.linspace(0, 1, N) * H[:, None], np.maximum.accumulate(o[..., 1], 1), o[..., 0]), H

    def wall(self, r, h, u=Q):
        """Target wall of outlines (r, h) holding each pot's clay, at fractions u of the height (Pot.wall)."""
        z = Q * h[:, None]; ro = at(Q, r); up = z >= self.floor[:, None]; w = np.ones(len(Q)); w[[0, -1]] = .5; dz = h[:, None] / (len(Q) - 1)
        def scale(t):                                      # Newton steps for the factor on t that holds the clay
            x, top = np.zeros((len(ro), 1)), 3 * ro.max(1, keepdims=True)
            for _ in range(12):
                ri = np.maximum(ro - x * t, 0); v = (np.pi * (ro ** 2 - np.where(up, ri ** 2, 0)) * w).sum(1, keepdims=True) * dz; d = (2 * np.pi * np.where(up, ri * t, 0) * w).sum(1, keepdims=True) * dz
                x = np.clip(x + (self.volume[:, None] - v) / np.maximum(d, 1e-9), 0, top)
            return x
        flat = scale(np.ones_like(ro)); L = np.c_[np.zeros(len(h)), np.cumsum(np.hypot(np.diff(ro, axis=1), np.diff(z, axis=1)), 1)]; L /= L[:, -1:]; p = self.profile; y = ring.look(L, p)
        b = np.clip(2 - flat[:, 0] * up.sum(1) / np.where(up, y, 0).sum(1), 0, 1)[:, None]; t = 1 - b + b * y / p.mean(1, keepdims=True); return at(u, scale(t) * t)

    def wall_now(self, n=30):
        P, f = self.P, self.floor[:, None]; top = P[:, 1, :, 1].max(1)[:, None]; z = f + np.linspace(0, 1, n) * (top - f)
        side = lambda s: interp(z, np.maximum.accumulate(P[:, s, :, 1], 1), P[:, s, :, 0]); return z, side(1) - side(0)

    def low_share(self, r=None, h=None):
        """Share of the clay below the height where the fingers normally start, now or for target outlines (Pot.low_share)."""
        now = r is None
        if now:
            r, h = self.outline()
        q = np.linspace(0, 1, 801); z = q * h[:, None]; ro = at(q, r); w = interp(z, *self.wall_now()) if now else self.wall(r, h, q)
        ri = np.where(z < self.floor[:, None], 0, np.maximum(ro - w, 0)); a = ro ** 2 - ri ** 2; m = (a[:, 1:] + a[:, :-1]) / 2; return (m * (z[:, 1:] <= (self.floor + FINGER_R)[:, None])).sum(1) / m.sum(1)

    def pull(self, r, h, gap, low):
        """One pull towards aim outlines (r, h), pinching gap (B,) times their wall, from the low start where low (B,) is true; then the base may narrow.
        Returns the log odds of a collapse minus the model's cut (above 0 the model calls a collapse), and how unlike any fitted pull it is (0 to 1)."""
        w = self.model; P, z = ring.pull(ring.resample(self.P), at(U, r), gap[:, None] * self.wall(r, h, U), h, self.floor, np.where(low, LOW, np.nan), w["c"], w["fix"]); self.P = ring.resample(P); self.narrow_foot(); f = w["fall"]
        x = np.clip((z - f["mu"]) / f["sd"], -f["lim"], f["lim"]); dot = x @ f["seen"].T; q = np.sqrt(3 * np.maximum((x ** 2).sum(1)[:, None] + (f["seen"] ** 2).sum(1) - 2 * dot, 0)) / f["reach"]; K = (1 + q) * np.exp(-q)
        return (K + f["line"] * dot / x.shape[1]) @ f["weights"] + f["base"] - ring.CUT, 1 - K.max(1)

    def narrow_foot(self):
        """Pot.narrow_foot on sections."""
        p, f = self.P, self.floor; v = ring.clay(p, f); cut = np.maximum(p[:, 1, 0, 0] - p[:, 1, 1, 0], 0); p[:, 1, 0, 0] -= cut; p[:, 0, 0, 0] = np.maximum(p[:, 0, 0, 0] - cut, 1.6 * HOLE)
        inner = p[:, 0, 1:, 0].copy(); lo, hi = np.zeros(len(p)), np.full(len(p), .01)
        for _ in range(25):
            mid = (lo + hi) / 2; p[:, 0, 1:, 0] = np.maximum(inner - mid[:, None], 1.6 * HOLE); less = ring.clay(p, f) < v; lo, hi = np.where(less, mid, lo), np.where(less, hi, mid)
        p[:, 0, 1:, 0] = np.maximum(inner - hi[:, None], 1.6 * HOLE)

    def mean_wall(self, r, h):
        """Mean target wall from the floor up, as Pot.pull measures it."""
        f = (self.floor / h)[:, None]; return ring.look(f + np.linspace(0, 1, 50) * (1 - f), self.wall(r, h)).mean(1)


def script(m, r, h, stall=STALL, climb=CLIMB):
    """Pot.pull for many pots, one move: towards outlines r (B, N), h (B,). Changes m. Returns who still stands, and pulls used."""
    B = len(h); alive, ok, n, grow, idle = np.ones(B, bool), np.ones(B, bool), np.zeros(B, int), np.ones(B), np.zeros(B, int); share, want = m.low_share(r, h), m.mean_wall(r, h)
    r0, h0 = m.outline(); best, short = outline_error(r0, h0, r, h), np.abs(h0 - h)
    for _ in range(PASSES):
        k = np.flatnonzero(alive)
        if not len(k):
            break
        x = m.take(k); r0, h0 = x.outline(); f = 1 / np.maximum(1, np.maximum(np.abs(r0 - r[k]).max(1) / DR, np.abs(np.log(x.mean_wall(r0, h0) / want[k])) / THIN) / grow[k]); ar, ah = r0 + (r[k] - r0) * f[:, None], h0 + (h[k] - h0) * f
        asked = outline_error(r0, h0, ar, ah); fell = x.pull(ar, ah, np.full(len(k), GAP), x.low_share() - share[k] > .05)[0] > 0; m.put(k, x); n[k] += 1; r1, h1 = x.outline(); e = outline_error(r1, h1, r[k], h[k])
        grow[k] = np.where(asked - outline_error(r1, h1, ar, ah) < .3 * asked, np.minimum(4, 2 * grow[k]), grow[k]); left = np.abs(h1 - h[k]); moving = (best[k] - e >= stall) | (short[k] - left >= climb)
        best[k], short[k], idle[k] = np.minimum(best[k], e), np.minimum(short[k], left), np.where(moving, 0, idle[k] + 1); ok[k[fell]] = False; alive[k[fell | (e < TOL) | (idle[k] >= 2)]] = False
    return ok, n
