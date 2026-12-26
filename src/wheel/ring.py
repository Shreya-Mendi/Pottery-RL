"""Fast stand-in for Pot: the pot as a stack of rings, many pots at once. Constants are fitted to MuJoCo pulls by scripts/06_ring_fit.py.

State: the wall section, (B pots, inner/outer, K levels, [r, z]) in m, level 0 stuck to the wheel. One pull, per ring:
  shift    how far the two fingers ask the ring to move in or out. The finger springs swallow the first part (a yield threshold), and
           neighbouring rings share the rest, because the wall is one piece.
  squeeze  how much thinner they ask it to be, also with a threshold.
  length   each ring keeps its clay: what squeezing and widening take from the thickness and radius goes into the wall's length. Heights follow
           from length and tilt, so opening a pot lowers it.
On top sits a correction learned from the same pulls: a Gaussian process that compares the whole pull with every pull it was fitted on, and moves, thins and turns the rings
the way the most alike ones did.
Left out: anything that differs around the pot (wobble), clay pushed ahead of the fingers, and time.
"""
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

from .pot import FINGER_R, HOLE

K, PARAMS = 31, Path(__file__).with_name("ring_params.npz")
# thresholds in m at a 1 cm wall and 5 cm radius, with powers of wall and radius; slopes past the threshold; din: gain of pushes inward relative to outward;
# against, along: how much less a leaning wall moves when pushed against its lean (in on a flared wall, out on a closed one) and with it; widen: hoop stretch per unit of squeeze; share lengths in m; hoop: part of widening that thins the wall
TURN = .2                                                # share of the wall's own turning that a slice follows, before the learned part
THIN = .002                                               # thinnest wall, m; MuJoCo's own thinnest is over twice this
RISE, STEP = .25, (.6, 1.2)                              # least climb per length of wall, and heights of the first level above the wheel, in floors: MuJoCo stays inside both
LEVELS, SMALL = np.r_[1, 3:30:3, 30], .03                 # rings whose state the learned part compares; weight of thickness and turn next to position in it
CUT = -.5                                                 # log odds of a collapse from which the model calls one. Set on fitting potters: a lower cut stops too many sound throws, a higher one misses more collapses
START = dict(d0=.0015, d1=1.0, d2=.5, dg=.9, din=1.0, widen=.1, e0=.004, e1=0.0, eg=.6, Lu=.02, Le=.01, hoop=.5, hold=.02, against=.5, along=.3)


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


def slices(Q):
    """Log length and angle (rad, outer end up is positive) of each slice of the wall, from its inner to its outer point."""
    r, z = np.moveaxis(Q[:, 1] - Q[:, 0], 2, 0); return np.log(np.maximum(np.hypot(r, z), 1e-3)), np.arctan2(z, r)


def leaning(P):
    """Slope of the outside, dr/dz, at each ring."""
    return np.clip(np.gradient(P[:, 1, :, 0], axis=1) / np.maximum(np.gradient(P[:, 1, :, 1], axis=1), 2e-3), -3, 3)


def view(P, f, aim_H, floor, low):
    """What the learned correction compares pulls by. At LEVELS: radius, height, thickness, tilt of the wall's slice, slope of the outside, the fingers' push and squeeze, and what the physics f makes of them.
    Then for the whole pull: height, growth asked, whether the low start is off, how far the inside of the rim stands above the outside, floor, and base radius."""
    H, r, at = f["H0"][:, None], f["r0"], lambda x: x[:, LEVELS]
    return np.concatenate([3 * np.log(at(r) / .06), 2 * at(f["mid"][..., 1]) / H, 2 * np.log(at(f["t0"]) / .01), at(slices(P)[1]), at(leaning(P)), 20 * at(f["a"]), 4 * at(f["q"]), 20 * at(f["u"]) / at(r), 6 * at(f["e"]) / at(f["flat"]),
                           3 * np.log(H / .12), 10 * (aim_H[:, None] - H) / H, np.isnan(low)[:, None] * 1.5, (P[:, 0, -1, 1] - P[:, 1, -1, 1])[:, None] / FINGER_R, 100 * floor[:, None], 3 * np.log(r[:, :1] / .05)], 1)


def alike(A, B, reach, line):
    """How alike the views A and B are (Matern 3/2 kernel), plus a small straight-line part."""
    q = np.sqrt(3 * np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)) / reach; return (1 + q) * np.exp(-q) + line * (A @ B.T) / A.shape[1]


def learned(w, x):
    """The fitted Gaussian process at views x: per ring how far to move it (r, z, in pot heights), then what to do to its thickness (log factor) and the turn of its slice (rad), both times SMALL."""
    return alike(x * w["scale"], w["seen"], w["reach"], w["line"]) @ w["weights"] + w["mean"]


def press(P, aim_ro, aim_t, aim_H, floor, low, c):
    """The physics of one pull at the rings."""
    past = lambda x, d: np.sign(x) * np.sqrt(np.maximum(np.abs(x) - d, 0) ** 2 + 1e-10) * (np.abs(x) > d)
    mid, arm = P.mean(1), (P[:, 1] - P[:, 0]) / 2; r0 = mid[..., 0]; seg = np.diff(mid, axis=1); l0 = np.maximum(np.hypot(seg[..., 0], seg[..., 1]), 1e-6); ds = l0.mean(1)
    t0 = np.maximum(2 * np.hypot(arm[..., 0], arm[..., 1]), 5e-4); flat = np.maximum(P[:, 1, :, 0] - P[:, 0, :, 0], 5e-4); z0 = np.minimum(floor + FINGER_R, aim_H / 2)[:, None]
    start = np.where(np.isnan(low)[:, None], z0, np.minimum(low[:, None], z0)); rise = np.zeros_like(r0); avg = lambda x: (x[:, 1:] + x[:, :-1]) / 2
    s = np.clip(np.gradient(r0, axis=1) / np.maximum(np.gradient(mid[..., 1], axis=1), 1e-4), -4, 4); give = lambda v: 1 / (1 + (c["against"] * np.maximum(-np.sign(v) * s, 0)) ** 2 + (c["along"] * np.maximum(np.sign(v) * s, 0)) ** 2)
    for _ in range(3):                                     # a ring meets the fingers after the wall below it has already grown
        zo, zi = P[:, 1, :, 1] + rise, P[:, 0, :, 1] + rise; zm = (zo + zi) / 2; on = lambda a: np.clip((zm - a) / .006 + .5, 0, 1) * np.clip((aim_H[:, None] - zm) / .006 + 1, 0, 1)
        both, outer = on(z0), on(start); H = aim_H[:, None]; do = P[:, 1, :, 0] - look(zo / H, aim_ro); di = look(zi / H, aim_ro) - look(zi / H, aim_t) - P[:, 0, :, 0]
        ask = np.where(di + do > 0, (di - do) / 2, np.maximum(di, 0) - np.maximum(do, 0)); one = di + do <= 0; size = np.maximum(t0, 1e-3) / .01
        thr = c["d0"] * size ** c["d1"] * (.05 / np.maximum(r0, .01)) ** c["d2"]; v = c["dg"] * past(ask, np.where(one, thr, thr / 2))
        v = np.where(both >= outer, v, c["dg"] * past(-np.maximum(do, 0), thr)); w = np.maximum(both, outer) + c["hold"]; v = v * np.maximum(both, outer) / w
        e = c["eg"] * np.maximum(di + do - c["e0"] * size ** c["e1"], 0) * both; e = np.clip(share(e, np.ones_like(e), c["Le"], ds), 0, .85 * flat)
        v = np.where(v < 0, c["din"], 1) * give(v) * v + c["widen"] * e / flat * r0; u = share(v, w, c["Lu"], ds)
        r1 = np.maximum(r0 + u, 1.5 * HOLE); thin = np.maximum(1 - e / flat, .1) * (r0 / r1) ** c["hoop"]; t1 = t0 * thin
        l1 = l0 * avg(r0) * avg(t0) / (avg(r1) * avg(t1)); dr = np.diff(r1, axis=1); dz = np.sqrt(np.maximum(l1 ** 2 - dr ** 2, (.05 * l1) ** 2)) * np.where(seg[..., 1] < 0, -1, 1)
        z1 = mid[:, :1, 1] + np.c_[np.zeros(len(P)), np.cumsum(dz, 1)]; rise = z1 - mid[..., 1]
    return dict(a=np.where(both > .5, ask, -np.maximum(do, 0) * outer) / r0, q=np.maximum(di + do, 0) * both / flat,
                u=u, e=e, r0=r0, t0=t0, flat=flat, l0=l0, mid=mid, arm=arm, thin=thin, r1=r1, z1=z1, H0=P[:, 1, :, 1].max(1))


def risk(P, f, aim_H, low):
    """What the collapse rule looks at besides view(), from the physics alone: strongest and mean push out and in, strongest and mean squeeze, base width, how slender the pot gets, sharpest bend, thinnest wall
    (for its radius and in m), height and growth asked, how far it widens above the base, the most it leans out and in, and whether the low start is off."""
    a, q, lean, H = f["a"], f["q"], leaning(P), f["H0"]
    return np.stack([a.max(1), -a.min(1), q.max(1), np.log(P[:, 1, 0, 0]), f["z1"][:, -1] / f["r1"].mean(1), np.abs(np.diff(f["u"], axis=1) / f["l0"]).max(1), np.log(f["t0"] / f["r0"]).min(1), np.log(f["flat"].min(1)),
                     np.log(H), np.maximum(a, 0).mean(1), np.maximum(-a, 0).mean(1), q.mean(1), (aim_H - H) / H, np.log(P[:, 1, :, 0].max(1) / P[:, 1, 0, 0]), lean.max(1), lean.min(1), np.isnan(low) * 1.0], 1)


def falls(w, x):
    """Collapse rule on risk() and view(): a logistic rule that weighs the fitted pulls by how alike they are. The log odds of a collapse minus CUT, so above 0 means the pot collapses."""
    return alike(np.clip((x - w["mu"]) / w["sd"], -w["lim"], w["lim"]), w["seen"], w["reach"], w["line"]) @ w["weights"] + w["base"] - CUT


def close(P, f, floor, dr=0.0, dz=0.0, dt=0.0, da=0.0):
    """The new section from the rings of press(), moved by dr, dz (m), their thickness by a factor exp(dt), their slice of the wall (inner to outer point) turned by da more than TURN of what the wall
    turns. Moving them stretches the wall, which thins it. The clay stays the same, and so does the foot, which is stuck to the wheel."""
    n = lambda r, z: np.maximum(np.hypot(np.diff(r, axis=1), np.diff(z, axis=1)), 1e-6) * (r[:, 1:] + r[:, :-1]) / 2
    r1 = np.maximum(f["r1"] + dr, 1.5 * HOLE); z1 = f["z1"] + dz; s = np.clip(n(f["r1"], f["z1"]) / n(r1, z1), .5, 2); thin = f["thin"] * np.c_[s[:, :1], (s[:, 1:] + s[:, :-1]) / 2, s[:, -1:]] * np.exp(dt)
    r0, z0 = np.moveaxis(f["mid"], 2, 0); arm = f["arm"]; tan = lambda r, z: np.arctan2(np.gradient(z, axis=1), np.gradient(r, axis=1)); a = TURN * (tan(r1, z1) - tan(r0, z0)) + da; ca, sa = np.cos(a), np.sin(a)
    arm = np.stack([ca * arm[..., 0] - sa * arm[..., 1], sa * arm[..., 0] + ca * arm[..., 1]], -1) * thin[..., None]; new = np.stack([r1, z1], -1); Q = np.stack([new - arm, new + arm], 1)
    Q[..., 0] = np.maximum(Q[..., 0], .5 * HOLE); Q[..., 1] = np.maximum(Q[..., 1], 0); Q[:, :, 0] = P[:, :, 0]; return sound(pieces(Q), clay(P, floor), floor)


def pull(P, aim_ro, aim_t, aim_H, floor, low, c, fix=None):
    """One pull on B pots. aim_ro, aim_t (B, n): target outer radius and commanded gap between the fingers at equal heights up to aim_H (B,).
    low (B,): height where the outer finger starts, or nan. Returns the new sections and what the collapse rule looks at."""
    f = press(P, aim_ro, aim_t, aim_H, floor, low, c); x = view(P, f, aim_H, floor, low); z = np.concatenate([risk(P, f, aim_H, low), x], 1)
    if fix is None:
        return close(P, f, floor), z
    dr, dz, dt, da = np.split(learned(fix, x), 4, 1); H = f["H0"][:, None]; dr, dz = dr * H, dz * H; dr[:, 0] = dz[:, 0] = 0
    return close(P, f, floor, dr, dz, np.clip(dt / SMALL, -.5, .5), np.clip(da / SMALL, -.5, .5)), z


def clay(Q, floor):
    """Clay in sections with their floors, m3: the area inside the edge, turned around the axis."""
    B = len(Q); at = lambda r, z: np.stack([np.broadcast_to(r, B), np.broadcast_to(z, B)], -1)[:, None]
    r, z = np.moveaxis(np.concatenate([at(HOLE, 0.0), Q[:, 1], Q[:, 0, :0:-1], at(HOLE, floor), at(HOLE, 0.0)], 1), 2, 0)
    return np.pi * (np.diff(z, axis=1) * (r[:, 1:] ** 2 + r[:, 1:] * r[:, :-1] + r[:, :-1] ** 2) / 3).sum(1)


def pieces(Q, cell=.012):
    """The wall as straight pieces of about one MuJoCo cell, as Pot._regrid leaves it after every pull: finer ripples than that cannot last."""
    Q = resample(Q); C = Q[:, :, 1:]; n = np.maximum(np.round(np.hypot(*np.moveaxis(np.diff(C[:, 1], axis=1), 2, 0)).sum(1) / cell), 3).astype(int); q = np.linspace(0, 1, K - 1); out = Q.copy()
    for m in np.unique(n):
        k = n == m; c = np.linspace(0, 1, m + 1); at = lambda x, d: np.stack([np.interp(x, d, np.eye(len(d))[i]) for i in range(len(d))], 1); out[k, :, 1:] = np.einsum("ij,bsjx->bsix", at(q, c) @ at(c, q), C[k])
    return out


def upright(C, floor):
    """Curves (B, ..., K, [r, z]) that never fold: the first level above the wheel stays near the floor's height, and every piece above it climbs."""
    C = C.copy(); f = floor.reshape(-1, *[1] * (C.ndim - 3)); z = np.clip(C[..., 1, 1], STEP[0] * f, STEP[1] * f); d = np.diff(C[..., 1:, :], axis=-2); up = np.maximum(d[..., 1], RISE / np.sqrt(1 - RISE ** 2) * np.abs(d[..., 0]))
    C[..., 1, 1] = z; C[..., 2:, 1] = z[..., None] + np.cumsum(up, -1); return C


def sound(Q, v, floor, rounds=4):
    """No folds, no wall under THIN, and exactly v (B,) of clay: the whole wall gets thicker or thinner about its middle (secant steps). The ring on the wheel stays."""
    m, a = upright(Q.mean(1), floor), (Q[:, 1] - Q[:, 0]) / 2; t = np.gradient(m, axis=1); n = np.stack([t[..., 1], -t[..., 0]], -1) / np.maximum(np.hypot(t[..., 0], t[..., 1]), 1e-9)[..., None]
    a = a + np.maximum(THIN / 2 - (a * n).sum(-1), 0)[..., None] * n; k = np.ones(len(Q))
    def put(k):
        x = k[:, None, None] * a; S = np.stack([m - x, m + x], 1); S[..., 0] = np.maximum(S[..., 0], .5 * HOLE); S[..., 1] = np.maximum(S[..., 1], 0); S[:, :, 0] = Q[:, :, 0]; return resample(upright(S, floor))
    for _ in range(rounds):
        now = clay(put(k), floor); d = (clay(put(k * 1.01), floor) - now) / (.01 * k); k = np.clip(k + np.clip((v - now) / np.maximum(d, 1e-9), -.2, .2), .5, 2)
    return put(k)


def curves(P, n=51):
    """Outer radius at n equal heights, horizontal wall there, and the height, for sections (B, 2, K, 2)."""
    out = []
    for p in P:
        H = p[1, :, 1].max(); z = np.linspace(0, H, n); f = lambda s: np.interp(z, np.maximum.accumulate(p[s, :, 1]), p[s, :, 0]); out.append((f(1), f(1) - f(0), H))
    return [np.array(x) for x in zip(*out)]


def save(w, path=PARAMS):
    """Fitted model {c, fix, fall} to one npz, names joined by a dot."""
    np.savez_compressed(path, **{f"{a}.{b}": np.asarray(v, "f4" if np.ndim(v) > 1 else float) for a, d in w.items() for b, v in d.items()})


def load(path=PARAMS):
    w = {}
    with np.load(path) as f:
        for k in f.files:
            a, b = k.split("."); w.setdefault(a, {})[b] = f[k] if f[k].ndim else float(f[k])
    return w
