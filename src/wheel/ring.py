"""Fast stand-in for Pot: the pot as a stack of rings, many pots at once. Constants are fitted to MuJoCo pulls by scripts/06_ring_fit.py.

State: the wall section, (B pots, inner/outer, K levels, [r, z]) in m, level 0 stuck to the wheel. One pull, per ring:
  shift    how far the two fingers ask the ring to move in or out. The finger springs swallow the first part (a yield threshold), and
           neighbouring rings share the rest, because the wall is one piece.
  squeeze  how much thinner they ask it to be, also with a threshold.
  length   each ring keeps its clay: what squeezing and widening take from the thickness and radius goes into the wall's length. Heights follow
           from length and tilt, so opening a pot lowers it.
On top sits a correction learned from the same pulls: first to the sideways movement, then to where the rings end up (radius and height).
Left out: anything that differs around the pot (wobble), clay pushed ahead of the fingers, and time.
"""
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d

from .pot import FINGER_R, HOLE

K, PARAMS = 31, Path(__file__).with_name("ring_params.npz")
# thresholds in m at a 1 cm wall and 5 cm radius, with powers of wall and radius; slopes past the threshold; din: gain of pushes inward relative to outward;
# widen: hoop stretch per unit of squeeze; share lengths in m; hoop: part of widening that thins the wall
START = dict(d0=.0015, d1=1.0, d2=.5, dg=.9, din=1.0, widen=.1, e0=.004, e1=0.0, eg=.6, Lu=.02, Le=.01, hoop=.5, hold=.02)


def resample(P):
    """Space the levels evenly along each surface (level 0, on the wheel, stays)."""
    out = np.empty((len(P), 2, K, 2)); out[:, :, 0] = P[:, :, 0]; n = P.shape[2] - 1; q = np.linspace(0, 1, K - 1)
    for s in range(2):
        C = P[:, s, 1:]; a = np.c_[np.zeros(len(P)), np.cumsum(np.hypot(*np.moveaxis(np.diff(C, axis=1), 2, 0)), 1)]; x = q[None] * a[:, -1:]
        i = np.clip((a[:, None, :] <= x[:, :, None] + 1e-15).sum(2) - 1, 0, n - 2); b = np.arange(len(P))[:, None]
        f = ((x - a[b, i]) / np.maximum(a[b, i + 1] - a[b, i], 1e-12))[..., None]; out[:, s, 1:] = C[b, i] * (1 - f) + C[b, i + 1] * f
    return out


def look(x, y):
    """y (B, n), given at equal spacing on [0, 1], read at x (B, m)."""
    p = np.clip(x, 0, 1) * (y.shape[1] - 1); i = np.minimum(p.astype(int), y.shape[1] - 2); f = p - i; b = np.arange(len(y))[:, None]
    return y[b, i] * (1 - f) + y[b, i + 1] * f


def share(v, w, L, ds):
    """Smooth field closest to v where w is large, with share length L; zero at level 0. All pots at once, as one tridiagonal system."""
    B, n = v.shape; k = (L / ds) ** 2; k = np.repeat(k[:, None], n - 1, 1); d = w.copy(); d[:, 1:] += k; d[:, :-1] += k; up, lo = np.zeros((B, n)), np.zeros((B, n))
    up[:, 1:] = -k; lo[:, :-1] = -k; d[:, 0] = 1; up[:, 1] = 0; rhs = w * v; rhs[:, 0] = 0
    return solve_banded((1, 1), np.stack([up.ravel(), d.ravel(), lo.ravel()]), rhs.ravel(), check_finite=False).reshape(B, n)


def describe(P, r0, t0, flat, l0, ds, zm, ask, di, do, both, outer, u, e, aim_H):
    """What the learned correction sees at each ring, all without units: the asks at several spreads, the ring itself, and the whole pull."""
    one = np.ones_like(r0); n = r0.shape[1]; rep = lambda x: np.repeat(np.asarray(x, float)[:, None], n, 1); a = np.where(both > .5, ask, -np.maximum(do, 0) * outer) / r0
    q = np.maximum(di + do, 0) * both / flat; soft = [share(a, one, L, ds) for L in (.008, .025, .08)]; sq = [share(q, one, L, ds) for L in (.008, .03)]; H = P[:, 1, :, 1].max(1)
    tilt = np.gradient(r0, axis=1) / np.maximum(l0.mean(1), 1e-6)[:, None]
    return np.stack([10 * u / r0, 10 * a, *[10 * x for x in soft], 3 * q, *[3 * x for x in sq], 3 * e / flat, 10 * di / r0 * both, 10 * do / r0 * outer, np.log(t0 / r0), np.log(r0 / .06), zm / H[:, None], tilt, both, outer,
                     rep(10 * np.abs(a).max(1)), rep(10 * a.mean(1)), rep(3 * q.mean(1)), rep(10 * (aim_H - H) / H), rep(H / r0.mean(1)), rep(np.log(r0[:, 0] / .06)), rep(10 * u.max(1) / .06), rep(10 * u.min(1) / .06)], -1)


def target(P, aim_ro, aim_t, aim_H, floor, low):
    """More for the learned correction, per ring: slope and bend of the target, slope of the pot, clearances in finger radii, sizes."""
    K = P.shape[2]; zm = P.mean(1)[..., 1]; H = P[:, 1, :, 1].max(1); aH = aim_H[:, None]; h = aH / (aim_ro.shape[1] - 1); q = zm / aH; rep = lambda x: np.repeat(x[:, None], K, 1); cut = lambda x: np.clip(x, -3, 3)
    want = np.gradient(aim_ro, axis=1) / h; bend = np.gradient(gaussian_filter1d(want, 1.5, axis=1), axis=1) / h * FINGER_R; want = cut(look(q, want)); lean = leaning(P)
    vol = (np.pi * (P[:, 1, :, 0] ** 2 - P[:, 0, :, 0] ** 2) * np.gradient(P[:, 1, :, 1], axis=1)).sum(1)
    return np.stack([want, cut(look(q, bend)), lean, want - lean, cut((aH - zm) / FINGER_R), np.clip((H[:, None] - zm) / FINGER_R, 0, 4), np.clip((zm - floor[:, None]) / FINGER_R, -1, 4), rep(np.log(H / .15)),
                     rep(np.log(vol / 7e-4)), rep(100 * floor), np.log(look(q, aim_t) / .01), np.log(look(q, aim_ro) / .06), rep(np.isnan(low) * 1.0)], -1)


def leaning(P):
    """Slope of the outside, dr/dz, at each ring."""
    return np.clip(np.gradient(P[:, 1, :, 0], axis=1) / np.maximum(np.gradient(P[:, 1, :, 1], axis=1), 2e-3), -3, 3)


def side_view(phi, m):
    """Inputs of the sideways correction: the ring, some rings above and below it, its level, and target()."""
    B, n, _ = phi.shape; near = [phi[:, np.clip(np.arange(n) + o, 0, n - 1)][..., [1, 5, 8, 10, 11, 12, 14]] for o in (-8, -4, -2, 2, 4, 8)]
    return np.concatenate([phi, *near, np.repeat(np.linspace(0, 1, n)[None, :, None], B, 0), m], -1)


def end_view(phi, m):
    """Inputs of the end correction: the ring, the mean of everything below it (heights add up), its level, and target()."""
    B, n, _ = phi.shape; return np.concatenate([phi, np.cumsum(phi, 1) / np.arange(1, n + 1)[None, :, None], np.repeat(np.linspace(0, 1, n)[None, :, None], B, 0), m], -1)


def learned(w, x):
    """One fitted learner: ridge on x plus fixed random tanh features ("A"), or a small net with two hidden layers."""
    x = np.clip((x - w["mu"]) / w["sd"], -4, 4)
    if "A" in w:
        return np.concatenate([x, np.tanh(x @ w["A"] + w["b"])], -1) @ w["W"] + w["c"]
    return (np.tanh(np.tanh(x @ w["W0"] + w["b0"]) @ w["W1"] + w["b1"]) @ w["W2"] + w["b2"])[..., 0] * w["scale"]


def side(fix, x):
    """Sideways correction, share of the ring's radius: half from the ridge, half from the nets' mean. The ring on the wheel stays."""
    g = (learned(fix["ridge"], x) + np.mean([learned(w, x) for w in fix["nets"]], 0)) / 2; g[:, 0] = 0; return g


def press(P, aim_ro, aim_t, aim_H, floor, low, c, g=0.0):
    """The physics of one pull at the rings, plus a sideways correction g (share of the radius)."""
    past = lambda x, d: np.sign(x) * np.sqrt(np.maximum(np.abs(x) - d, 0) ** 2 + 1e-10) * (np.abs(x) > d)
    mid, arm = P.mean(1), (P[:, 1] - P[:, 0]) / 2; r0 = mid[..., 0]; seg = np.diff(mid, axis=1); l0 = np.maximum(np.hypot(seg[..., 0], seg[..., 1]), 1e-6); ds = l0.mean(1)
    t0 = np.maximum(2 * np.hypot(arm[..., 0], arm[..., 1]), 5e-4); flat = np.maximum(P[:, 1, :, 0] - P[:, 0, :, 0], 5e-4); z0 = np.minimum(floor + FINGER_R, aim_H / 2)[:, None]
    start = np.where(np.isnan(low)[:, None], z0, np.minimum(low[:, None], z0)); rise = np.zeros_like(r0); avg = lambda x: (x[:, 1:] + x[:, :-1]) / 2
    for _ in range(3):                                     # a ring meets the fingers after the wall below it has already grown
        zo, zi = P[:, 1, :, 1] + rise, P[:, 0, :, 1] + rise; zm = (zo + zi) / 2; on = lambda a: np.clip((zm - a) / .006 + .5, 0, 1) * np.clip((aim_H[:, None] - zm) / .006 + 1, 0, 1)
        both, outer = on(z0), on(start); H = aim_H[:, None]; do = P[:, 1, :, 0] - look(zo / H, aim_ro); di = look(zi / H, aim_ro) - look(zi / H, aim_t) - P[:, 0, :, 0]
        ask = np.where(di + do > 0, (di - do) / 2, np.maximum(di, 0) - np.maximum(do, 0)); one = di + do <= 0; size = np.maximum(t0, 1e-3) / .01
        thr = c["d0"] * size ** c["d1"] * (.05 / np.maximum(r0, .01)) ** c["d2"]; v = c["dg"] * past(ask, np.where(one, thr, thr / 2))
        v = np.where(both >= outer, v, c["dg"] * past(-np.maximum(do, 0), thr)); w = np.maximum(both, outer) + c["hold"]; v = v * np.maximum(both, outer) / w
        e = c["eg"] * np.maximum(di + do - c["e0"] * size ** c["e1"], 0) * both; e = np.clip(share(e, np.ones_like(e), c["Le"], ds), 0, .85 * flat)
        v = np.where(v < 0, c["din"], 1) * v + c["widen"] * e / flat * r0; u0 = share(v, w, c["Lu"], ds)
        u = u0 + g * r0; r1 = np.maximum(r0 + u, 1.5 * HOLE); thin = np.maximum(1 - e / flat, .1) * (r0 / r1) ** c["hoop"]; t1 = t0 * thin
        l1 = l0 * avg(r0) * avg(t0) / (avg(r1) * avg(t1)); dr = np.diff(r1, axis=1); dz = np.sqrt(np.maximum(l1 ** 2 - dr ** 2, (.05 * l1) ** 2)) * np.where(seg[..., 1] < 0, -1, 1)
        z1 = mid[:, :1, 1] + np.c_[np.zeros(len(P)), np.cumsum(dz, 1)]; rise = z1 - mid[..., 1]
    return dict(phi=describe(P, r0, t0, flat, l0, ds, zm, ask, di, do, both, outer, u0, e, aim_H), a=np.where(both > .5, ask, -np.maximum(do, 0) * outer) / r0, q=np.maximum(di + do, 0) * both / flat,
                u=u, e=e, r0=r0, t0=t0, flat=flat, l0=l0, mid=mid, arm=arm, thin=thin, r1=r1, z1=z1, H0=P[:, 1, :, 1].max(1))


def risk(P, f, aim_H, low):
    """What the collapse rule looks at, from the physics alone: strongest and mean push out and in, strongest and mean squeeze, base width, how slender the pot gets, sharpest bend, thinnest wall
    (for its radius and in m), height and growth asked, how far it widens above the base, the most it leans out and in, and whether the low start is off."""
    a, q, lean, H = f["a"], f["q"], leaning(P), f["H0"]
    return np.stack([a.max(1), -a.min(1), q.max(1), np.log(P[:, 1, 0, 0]), f["z1"][:, -1] / f["r1"].mean(1), np.abs(np.diff(f["u"], axis=1) / f["l0"]).max(1), np.log(f["t0"] / f["r0"]).min(1), np.log(f["flat"].min(1)),
                     np.log(H), np.maximum(a, 0).mean(1), np.maximum(-a, 0).mean(1), q.mean(1), (aim_H - H) / H, np.log(P[:, 1, :, 0].max(1) / P[:, 1, 0, 0]), lean.max(1), lean.min(1), np.isnan(low) * 1.0], 1)


def falls(w, x):
    """Collapse rule on risk(): above 0 means the pot collapses."""
    return np.clip((x - w["mu"]) / w["sd"], -4, 4) @ w["b"] + w["b0"]


def close(P, f, dr=0.0, dz=0.0):
    """The new section from the rings of press(), moved by dr, dz (m). Moving them stretches the wall, which thins it so that the clay stays the same."""
    n = lambda r, z: np.maximum(np.hypot(np.diff(r, axis=1), np.diff(z, axis=1)), 1e-6) * (r[:, 1:] + r[:, :-1]) / 2
    r1 = np.maximum(f["r1"] + dr, 1.5 * HOLE); z1 = f["z1"] + dz; s = np.clip(n(f["r1"], f["z1"]) / n(r1, z1), .5, 2); thin = f["thin"] * np.c_[s[:, :1], (s[:, 1:] + s[:, :-1]) / 2, s[:, -1:]]
    r0, z0 = np.moveaxis(f["mid"], 2, 0); arm = f["arm"]; tan = lambda r, z: np.arctan2(np.gradient(z, axis=1), np.gradient(r, axis=1)); a = tan(r1, z1) - tan(r0, z0); a[:, 0] = 0; ca, sa = np.cos(a), np.sin(a)
    arm = np.stack([ca * arm[..., 0] - sa * arm[..., 1], sa * arm[..., 0] + ca * arm[..., 1]], -1) * thin[..., None]; new = np.stack([r1, z1], -1); Q = np.stack([new - arm, new + arm], 1)
    Q[:, :, 0, 1] = 0; Q[..., 0] = np.maximum(Q[..., 0], .5 * HOLE); Q[..., 1] = np.maximum(Q[..., 1], 0); return resample(Q)


def pull(P, aim_ro, aim_t, aim_H, floor, low, c, fix=None):
    """One pull on B pots. aim_ro, aim_t (B, n): target outer radius and commanded gap between the fingers at equal heights up to aim_H (B,).
    low (B,): height where the outer finger starts, or nan. Returns the new sections and what the collapse rule looks at."""
    X = (P, aim_ro, aim_t, aim_H, floor, low); f = press(*X, c); z = risk(P, f, aim_H, low)
    if fix is None:
        return close(P, f), z
    m = target(*X); f = press(*X, c, side(fix, side_view(f["phi"], m))); x = end_view(f["phi"], m); dr, dz = [learned(fix[k], x) * f["H0"][:, None] for k in ("end_r", "end_z")]; dr[:, 0] = dz[:, 0] = 0
    return close(P, f, dr, dz), z


def curves(P, n=51):
    """Outer radius at n equal heights, horizontal wall there, and the height, for sections (B, 2, K, 2)."""
    out = []
    for p in P:
        H = p[1, :, 1].max(); z = np.linspace(0, H, n); f = lambda s: np.interp(z, np.maximum.accumulate(p[s, :, 1]), p[s, :, 0]); out.append((f(1), f(1) - f(0), H))
    return [np.array(x) for x in zip(*out)]


def save(w, path=PARAMS):
    """Fitted model to one npz: nested dicts and lists become names joined by dots."""
    flat = {}
    def walk(k, v):
        if isinstance(v, (dict, list)):
            for a, b in (v.items() if isinstance(v, dict) else enumerate(v)):
                walk(f"{k}.{a}" if k else str(a), b)
        else:
            flat[k] = np.asarray(v, "f4" if np.ndim(v) else float)
    walk("", w); np.savez_compressed(path, **flat)


def load(path=PARAMS):
    w = {}
    with np.load(path) as f:
        for k in f.files:
            *a, z = k.split("."); d = w
            for q in a:
                d = d.setdefault(q, {})
            d[z] = f[k] if f[k].ndim else float(f[k])
    w["fix"]["nets"] = [w["fix"]["nets"][k] for k in sorted(w["fix"]["nets"], key=int)]; return w
