"""Fit the ring model (src/wheel/ring.py) to random MuJoCo pulls, and judge it once on three potters it never saw. Pass mark: PLAN.md log, step 6.

Usage: python scripts/06_ring_fit.py cv      development: leave out one fitting potter at a time
       python scripts/06_ring_fit.py judge   fit on all fitting potters, judge on the three, write src/wheel/ring_params.npz and data/outputs/06_ring_fit.json
"""
import importlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.wheel import ring as M, stress as S  # noqa: E402
from src.wheel.pot import Pot, outline_error  # noqa: E402

D = importlib.import_module("06_ring_data"); U = np.linspace(0, 1, 61)


def load():
    rows = [json.loads(s) for s in D.OUT.read_text().splitlines()]; X = {k: [] for k in ("P", "aim_ro", "aim_t", "aim_H", "floor", "low")}; after = []
    for q in rows:
        w = np.array(S.WALL[q["shape"], q["kg"]]) / 1000; r, h = np.array(q["aim_r"]), q["aim_h"]
        p = Pot.__new__(Pot); p.volume, p.floor, p.profile = q["kg"] / S.RHO, w[0], w[1:]
        for k, v in dict(P=M.resample(np.array(q["before"])[None])[0], aim_ro=np.interp(U, np.linspace(0, 1, len(r)), r), aim_t=q["gap"] * p.wall(r, h, U * h), aim_H=h, floor=w[0],
                         low=np.nan if q["low"] is None else q["low"]).items():
            X[k].append(v)
        after.append(M.resample(np.array(q["after"] or q["before"])[None])[0])
    return rows, {k: np.array(v) for k, v in X.items()}, np.array(after)


def pick(X, k):
    return {a: b[k] for a, b in X.items()}


def errors(P, Q):
    a, b = M.curves(P), M.curves(Q)
    return np.array([100 * outline_error(r, h, s, g) for r, h, s, g in zip(a[0], a[2], b[0], b[2])])


def height(P):
    return 100 * P[:, 1, :, 1].max(1)


def fit_shape(X, Y):
    lo = dict(d0=0, d1=-2, d2=-2, dg=.3, din=.2, widen=-.5, e0=0, e1=-2, eg=.05, Lu=.001, Le=.001, hoop=0, hold=.001)
    hi = dict(d0=.01, d1=4, d2=4, dg=1.5, din=2, widen=2, e0=.015, e1=3, eg=1.2, Lu=.15, Le=.06, hoop=1, hold=1)
    keys = list(M.START); T = M.curves(Y)

    def res(v):
        P, _ = M.pull(**X, c=dict(zip(keys, v))); d = (P - Y)[:, :, ::2]; G = M.curves(P)
        return 100 * np.r_[d.ravel() / np.sqrt(d[0].size), (G[1] - T[1]).ravel() / np.sqrt(T[1].shape[1]), G[2] - T[2]]
    s = least_squares(res, [M.START[k] for k in keys], bounds=([lo[k] for k in keys], [hi[k] for k in keys]), x_scale=[max(abs(M.START[k]), .2 * (hi[k] - lo[k])) for k in keys], loss="soft_l1", f_scale=.05, diff_step=1e-3, max_nfev=60)
    return dict(zip(keys, map(float, s.x)))


def spread(x):
    x = x.reshape(-1, x.shape[-1]); return dict(mu=x.mean(0), sd=x.std(0) + 1e-3)


def fit_ridge(x, y, n=1200, lam=900, sc=.35, rounds=4, seed=0):
    """Ridge on the inputs and n fixed random tanh features. Refitted a few times with each pull weighted by one over its error, so that it lowers the mean distance (as the pass mark does), not its square."""
    B, R, k = x.shape; g = np.random.default_rng(seed); w = dict(spread(x), A=g.normal(size=(k, n)) * sc * 5 / np.sqrt(k), b=g.uniform(-1.5, 1.5, n)); z = np.clip((x.reshape(-1, k) - w["mu"]) / w["sd"], -4, 4)
    G = np.concatenate([z, np.tanh(z @ w["A"] + w["b"])], 1); t = y.ravel(); p = np.ones(B)
    for _ in range(rounds):
        q = np.repeat(p / p.mean(), R); m, t0 = q @ G / len(q), q @ t / len(q); H = G - m; w["W"] = np.linalg.solve((H * q[:, None]).T @ H + lam * np.eye(G.shape[1]), (H * q[:, None]).T @ (t - t0)); w["c"] = float(t0 - m @ w["W"])
        e = np.sqrt(((t - G @ w["W"] - w["c"]).reshape(B, R) ** 2).mean(1)); p = 1 / np.maximum(e, np.median(e) / 2)
    return w


def fit_net(x, y, seed, h=64, epochs=150, lr=3e-3, decay=.3, noise=.05):
    """Two hidden layers, trained with Adam on the mean over pulls of the root mean square ring error."""
    B, R, k = x.shape; s, scale = spread(x), y.std(); g = np.random.default_rng(seed); f = lambda *a: g.normal(size=a).astype("f4"); X, T = np.clip((x - s["mu"]) / s["sd"], -4, 4).astype("f4"), (y / scale).astype("f4")
    W = [f(k, h) / np.sqrt(k), 0 * f(h), f(h, h) / np.sqrt(h), 0 * f(h), .1 * f(h, 1) / np.sqrt(h), 0 * f(1)]; m, v = [0 * w for w in W], [0 * w for w in W]; n, i = B // 32 + 1, 0
    for _ in range(epochs):
        for j in np.array_split(g.permutation(B), n):
            i += 1; a = X[j].reshape(-1, k); a = a + noise * f(*a.shape); h1 = np.tanh(a @ W[0] + W[1]); h2 = np.tanh(h1 @ W[2] + W[3]); d = (h2 @ W[4] + W[5]).reshape(len(j), R) - T[j]
            gy = (d / np.sqrt((d ** 2).mean(1, keepdims=True) + .01) / R / len(j)).reshape(-1, 1); g2 = gy @ W[4].T * (1 - h2 ** 2); g1 = g2 @ W[2].T * (1 - h1 ** 2); step = lr / 2 * (1 + np.cos(np.pi * i / n / epochs))
            for q, G in enumerate([a.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ gy, gy.sum(0)]):
                m[q] = .9 * m[q] + .1 * G; v[q] = .999 * v[q] + .001 * G ** 2; W[q] = W[q] - step * (m[q] / (1 - .9 ** i) / (np.sqrt(v[q] / (1 - .999 ** i)) + 1e-8) + (0 if q % 2 else decay) * W[q])
    return dict(s, scale=float(scale), **dict(zip(("W0", "b0", "W1", "b1", "W2", "b2"), W)))


def landed(f, Y):
    """Where each ring really ended up: the point of the true wall as far along it as the model puts that ring."""
    along = lambda p: np.c_[np.zeros(len(p)), np.cumsum(np.hypot(*np.moveaxis(np.diff(p, axis=1), 2, 0)), 1)]; y = Y.mean(1); a, s = along(y), along(np.stack([f["r1"], f["z1"]], -1)); a, s = a / a[:, -1:], s / s[:, -1:]
    return [np.array([np.interp(u, v, w) for u, v, w in zip(s, a, y[..., i])]) for i in (0, 1)]


def fit_fix(X, Y, c, nets=4):
    """The learned correction: sideways movement first, then where the rings end up once that is in. The ring on the wheel is left out."""
    m = M.target(**X); f = M.press(**X, c=c); x = M.side_view(f["phi"], m); y = (landed(f, Y)[0] - f["r1"]) / f["r0"]; w = dict(ridge=fit_ridge(x[:, 1:], y[:, 1:]), nets=[fit_net(x[:, 1:], y[:, 1:], s) for s in range(nets)])
    f = M.press(**X, c=c, g=M.side(w, x)); x = M.end_view(f["phi"], m); (r, z), H = landed(f, Y), f["H0"][:, None]
    return dict(w, end_r=fit_ridge(x[:, 1:], ((r - f["r1"]) / H)[:, 1:], sc=.2, seed=5), end_z=fit_ridge(x[:, 1:], ((z - f["z1"]) / H)[:, 1:], sc=.2, seed=5))


def fit_fall(z, fell, lam=.01):
    """Logistic rule on M.risk, both classes weighted equally, by Newton steps."""
    w = spread(z); Z = np.c_[np.ones(len(z)), np.clip((z - w["mu"]) / w["sd"], -4, 4)]; p = np.where(fell, .5 / max(fell.sum(), 1), .5 / max((~fell).sum(), 1)); s = np.where(fell, 1, -1); b = np.zeros(Z.shape[1]); D2 = np.r_[1e-9, np.full(Z.shape[1] - 1, 2 * lam)]
    for _ in range(40):
        q = expit(-s * (Z @ b)); b = b - np.linalg.solve((Z * (p * q * (1 - q))[:, None]).T @ Z + np.diag(D2), D2 * b - (p * s * q) @ Z)
    return dict(w, b=b[1:], b0=float(b[0]))


def fit(X, Y, ok):
    """Everything, from pulls: physics constants, learned correction, collapse rule."""
    H = pick(X, ok); c = fit_shape(H, Y[ok]); return dict(c=c, fix=fit_fix(H, Y[ok], c), fall=fit_fall(M.pull(**X, c=c)[1], ~ok))


def score(X, Y, ok, w):
    """Per pull: outline difference, how far the pull really moved it, height difference (all cm), and whether the model says collapse."""
    P, z = M.pull(**X, c=w["c"], fix=w["fix"]); return errors(P, Y), errors(X["P"], Y), np.abs(height(P) - height(Y)), M.falls(w["fall"], z) > 0, ok


def say(name, z):
    e, moved, dh, fall, ok = z; hit, calm = fall[~ok].mean() if (~ok).any() else np.nan, (~fall[ok]).mean()
    r = dict(pulls=len(ok), held=int(ok.sum()), outline_cm=np.median(e[ok]), outline_mean=e[ok].mean(), outline_p90=np.quantile(e[ok], .9), pull_moves_cm=np.median(moved[ok]), height_cm=np.median(dh[ok]), collapses_caught=hit, holds_right=calm, balanced=(hit + calm) / 2)
    print(name, {k: round(float(v), 4) for k, v in r.items()}, flush=True); return {k: float(v) for k, v in r.items()}


def left_out(q):
    rows, X, Y = load(); ok, pot = np.array([r["ok"] for r in rows]), np.array([r["potter"] for r in rows]); tr, te = ~np.isin(pot, D.CHECK) & (pot != q), pot == q
    return score(pick(X, te), Y[te], ok[te], fit(pick(X, tr), Y[tr], ok[tr]))


if __name__ == "__main__":
    rows, X, Y = load(); ok, pot = np.array([q["ok"] for q in rows]), np.array([q["potter"] for q in rows]); first = np.array([q["job"] for q in rows]) < D.JUDGE; check, a = np.isin(pot, D.CHECK) & first, ~np.isin(pot, D.CHECK)
    if sys.argv[1:] == ["cv"]:           # development: leave one fitting potter out at a time; the judging potters are not touched
        with ProcessPoolExecutor(4) as ex:
            Z = list(ex.map(left_out, np.unique(pot[a])))
        for q, z in zip(np.unique(pot[a]), Z):
            say(q, z)
        say("left out, all", [np.concatenate([z[k] for z in Z]) for k in range(5)])
    elif sys.argv[1:] == ["judge"]:
        w = fit(pick(X, a), Y[a], ok[a]); out = dict(constants=w["c"], fitted=say("fitted potters", score(pick(X, a), Y[a], ok[a], w))); M.save(w); w = M.load(); r = out["check"] = say("unseen potters", score(pick(X, check), Y[check], ok[check], w))
        t = time.time(); M.pull(**pick(X, a), c=w["c"], fix=w["fix"]); r["ms_per_pull"] = 1000 * (time.time() - t) / a.sum(); r["times_faster"] = float(np.mean([q["cpu_s"] for q, f in zip(rows, first) if f]) * 1000 / r["ms_per_pull"])
        r["pass"] = bool(r["outline_cm"] <= .05 and r["outline_cm"] <= r["pull_moves_cm"] / 3 and r["height_cm"] <= .1 and r["balanced"] >= .75 and r["times_faster"] >= 100); print(f"{r['ms_per_pull']:.2f} ms per pull, {r['times_faster']:.0f} times faster", "PASS" if r["pass"] else "FAIL")
        (ROOT / "data/outputs/06_ring_fit.json").write_text(json.dumps(out, indent=1))
    else:
        sys.exit(__doc__)
