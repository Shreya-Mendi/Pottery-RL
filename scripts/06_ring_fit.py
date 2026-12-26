"""Fit the ring model (src/wheel/ring.py) to MuJoCo pulls, and judge it once, pull by pull, on three potters it never saw. Pass mark: PLAN.md log, step 6.

Usage: python scripts/06_ring_fit.py cv      development: leave out one fitting potter at a time
       python scripts/06_ring_fit.py tune [minutes]   development: settings of the learned part (TUNED) by random search, scored on left-out fitting potters
       python scripts/06_ring_fit.py fit     fit on all fitting potters, write src/wheel/ring_params.npz and data/outputs/06_ring_fit.json
       python scripts/06_ring_fit.py judge   score the saved model on the fresh pulls of "06_ring_judge.py pulls". Once
"""
import importlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.wheel import ring as M, stress as S  # noqa: E402
from src.wheel.pot import Pot, outline_error  # noqa: E402

D = importlib.import_module("06_ring_data"); U = np.linspace(0, 1, 61); OUT = ROOT / "data/outputs/06_ring_fit.json"; FILES = [f for f in (D.OUT, D.OUT.with_name("06_ring_long.jsonl"), D.OUT.with_name("06_ring_visit.jsonl"), D.OUT.with_name("06_ring_script.jsonl")) if f.exists()]


# how much each part of ring.view counts, then the learned part's reach, straight-line share and noise. From "tune", on fitting potters only
TUNED = dict(radius=.284, level=1.64, wall=.441, tilt=.171, slope=1.51, push=.937, squeeze=.554, moved=.175, thinned=6, height=1.42, growth=.0507, low=.028, lip=1.45, floor=.139, base=.888, reach=8.76, line=.0966, noise=.0202)
GROUPS = [["French1", "Multani2", "Prajapati4"], ["French2", "French8", "Multani6"], ["French7", "French9", "Prajapati1"]]


def load(files=FILES):
    rows = [json.loads(s) for f in files for s in f.read_text().splitlines()]; X = {k: [] for k in ("P", "aim_ro", "aim_t", "aim_H", "floor", "low")}; after = []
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
    lo = dict(d0=0, d1=-2, d2=-2, dg=.3, din=.2, widen=-.5, e0=0, e1=-2, eg=.05, Lu=.001, Le=.001, hoop=0, hold=.001, against=0, along=0)
    hi = dict(d0=.01, d1=4, d2=4, dg=1.5, din=2, widen=2, e0=.015, e1=3, eg=1.2, Lu=.15, Le=.06, hoop=1, hold=1, against=5, along=5)
    keys = list(M.START); T = M.curves(Y)

    def res(v):
        P, _ = M.pull(**X, c=dict(zip(keys, v))); d = (P - Y)[:, :, ::2]; G = M.curves(P)
        return 100 * np.r_[d.ravel() / np.sqrt(d[0].size), (G[1] - T[1]).ravel() / np.sqrt(T[1].shape[1]), G[2] - T[2]]
    s = least_squares(res, [M.START[k] for k in keys], bounds=([lo[k] for k in keys], [hi[k] for k in keys]), x_scale=[max(abs(M.START[k]), .2 * (hi[k] - lo[k])) for k in keys], loss="soft_l1", f_scale=.05, diff_step=1e-3, max_nfev=60)
    return dict(zip(keys, map(float, s.x)))


def spread(x):
    x = x.reshape(-1, x.shape[-1]); return dict(mu=x.mean(0), sd=x.std(0) + 1e-3)


def landed(f, Y):
    """Where each ring really ended up: the point of the true wall as far along it as the model puts that ring."""
    along = lambda p: np.c_[np.zeros(len(p)), np.cumsum(np.hypot(*np.moveaxis(np.diff(p, axis=1), 2, 0)), 1)]; y = Y.mean(1); a, s = along(y), along(np.stack([f["r1"], f["z1"]], -1)); a, s = a / a[:, -1:], s / s[:, -1:]
    return [np.array([np.interp(u, v, w) for u, v, w in zip(s, a, y[..., i])]) for i in (0, 1)]


def lesson(X, Y, c):
    """What the learned part should see and say: the views, and how far MuJoCo's rings ended up from where the physics put them, laid out as in ring.learned."""
    f = M.press(**X, c=c); (r, z), H = landed(f, Y), f["H0"][:, None]; dr, dz = r - f["r1"], z - f["z1"]; dr[:, 0] = dz[:, 0] = 0; (t0, a0), (t1, a1) = M.slices(M.close(X["P"], f, X["floor"], dr, dz)), M.slices(Y)
    turn = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi; return M.view(X["P"], f, X["aim_H"], X["floor"], X["low"]), np.concatenate([dr / H, dz / H, M.SMALL * np.clip(t1 - t0, -.5, .5), M.SMALL * np.clip(turn, -.5, .5)], 1)


def solve(K, T, noise):
    """Weights and mean of the Gaussian process, solved twice: pulls it cannot explain the first time count less the second time."""
    m = T.mean(0); w = cho_solve(cho_factor(K + noise * np.eye(len(K)), check_finite=False), T - m, check_finite=False); e = np.sqrt((w ** 2).mean(1)); return cho_solve(cho_factor(K + np.diag(noise / np.clip(np.median(e) / e, .05, 2)), check_finite=False), T - m, check_finite=False), m


def widths(t):
    v = [t[k] for k in list(TUNED)[:15]]; return np.r_[np.repeat(v[:9], len(M.LEVELS)), v[9:]]


def fit_fix(X, Y, c, t=TUNED):
    """The learned correction: a Gaussian process on whole pulls."""
    V, T = lesson(X, Y, c); s = widths(t); V = V * s; w, m = solve(M.alike(V, V, t["reach"], t["line"]), T, t["noise"]); return dict(scale=s, seen=V, weights=w, mean=m, reach=float(t["reach"]), line=float(t["line"]))


def tune(minutes, seed=0):
    """Random steps on the logs of TUNED, kept when left-out potters get better: median and mean miss of the ring positions, and half the miss of the rim's height, in mm. Pulls from whole throws count twice, random ones half."""
    rows, X, Y = load(); pot, ok = np.array([q["potter"] for q in rows]), np.array([q["ok"] for q in rows]); n = ok & ~np.isin(pot, D.CHECK); X, Y, pot = pick(X, n), Y[n], pot[n]; c = fit_shape(X, Y); V, T = lesson(X, Y, c); H = 1000 * X["P"][:, 1, :, 1].max(1)
    kind = np.array([3 if "script" in q else 2 if "risk" in q else 1 if "goal" in q else 0 for q, k in zip(rows, n) if k]); out = [np.isin(pot, g) for g in GROUPS]; weight = np.array([.5, 1, 1, 2]); names = list(TUNED); g = np.random.default_rng(seed)
    def test(v):
        t = dict(zip(names, np.exp(v))); A = V * widths(t); K = M.alike(A, A, t["reach"], t["line"]); e, h = np.zeros(len(A)), np.zeros(len(A))
        for te in out:
            w, m = solve(K[np.ix_(~te, ~te)], T[~te], t["noise"]); d = K[np.ix_(te, ~te)] @ w + m - T[te]; e[te] = H[te] * np.sqrt((d[:, :2 * M.K] ** 2).sum(1) / M.K); h[te] = H[te] * np.abs(d[:, 2 * M.K - 1])
        return sum(weight[i] * (f(e[kind == i]) + .5 * f(h[kind == i])) for i in range(4) for f in (np.median, np.mean)) / weight.sum()
    v = np.log(list(TUNED.values())); best, step, end = test(v), .5, time.time() + 60 * minutes; print("start", round(best, 4), flush=True)
    while time.time() < end:
        u = v + step * g.normal(size=len(v)) * (g.random(len(v)) < .3); q = test(u); better = q < best; v, best, step = (u, q, min(step * 1.3, 1)) if better else (v, best, max(step * .95, .1))
        if better:
            print(round(best, 4), {k: float(f"{x:.3g}") for k, x in zip(names, np.exp(v))}, flush=True)


def fit_fall(z, fell, reach=8., line=.3, lam=.1, view=.4, rounds=30):
    """Collapse rule: kernel logistic regression on M.risk and, counted `view` as much, M.view. Every pull weighs the same, so it gives odds at the rate collapses really happen in the data. Newton steps, halved while they do not help."""
    w = spread(z); w["sd"] = w["sd"] / np.r_[np.ones(17), np.full(z.shape[1] - 17, view)]; lim = 4 * np.r_[np.ones(17), np.full(z.shape[1] - 17, view)]; A = np.clip((z - w["mu"]) / w["sd"], -lim, lim); K = M.alike(A, A, reach, line)
    s, y, a, b, one = np.where(fell, 1, -1), fell * 1., np.zeros(len(z)), float(np.log(fell.mean() / (1 - fell.mean()))), np.ones(len(z)); loss = lambda a, b: np.logaddexp(0, -s * (K @ a + b)).sum() + lam / 2 * a @ K @ a; now = loss(a, b)
    for _ in range(rounds):
        f = K @ a + b; p = expit(f); q = np.maximum(p * (1 - p), 1e-6); C = cho_factor(K + np.diag(lam / q), check_finite=False); u, v = cho_solve(C, f + (y - p) / q, check_finite=False), cho_solve(C, one, check_finite=False); b1 = u.sum() / v.sum(); a1 = u - b1 * v; t = 1.
        while (new := loss(a + t * (a1 - a), b + t * (b1 - b))) > now and t > 1e-3:
            t /= 2
        a, b, gain, now = a + t * (a1 - a), b + t * (b1 - b), now - new, new
        if gain < 1e-3:
            break
    return dict(w, seen=A, weights=a, base=float(b), reach=reach, line=line, lim=lim)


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
    if sys.argv[1:2] == ["tune"]:
        sys.exit(tune(float((sys.argv[2:] or [20])[0])))
    rows, X, Y = load(); ok, pot = np.array([q["ok"] for q in rows]), np.array([q["potter"] for q in rows]); first = np.array([q["job"] for q in rows]) < D.JUDGE; check, a = np.isin(pot, D.CHECK) & first, ~np.isin(pot, D.CHECK)
    if sys.argv[1:] == ["cv"]:           # development: leave one fitting potter out at a time; the judging potters are not touched
        with ProcessPoolExecutor(4) as ex:
            Z = list(ex.map(left_out, np.unique(pot[a])))
        for q, z in zip(np.unique(pot[a]), Z):
            say(q, z)
        say("left out, all", [np.concatenate([z[k] for z in Z]) for k in range(5)])
    elif sys.argv[1:] == ["fit"]:
        w = fit(pick(X, a), Y[a], ok[a]); M.save(w); w = M.load(); out = dict(constants=w["c"], fitted=say("fitted potters", score(pick(X, a), Y[a], ok[a], w)), seen_before=say("the judging pulls of 25 Dec, not a clean test any more", score(pick(X, check), Y[check], ok[check], w)))
        t = time.time(); M.pull(**pick(X, a), c=w["c"], fix=w["fix"]); out["ms_per_pull"] = 1000 * (time.time() - t) / a.sum(); out["times_faster"] = float(np.mean([q["cpu_s"] for q, f in zip(rows, first) if f]) * 1000 / out["ms_per_pull"]); print(f"{out['ms_per_pull']:.2f} ms per pull, {out['times_faster']:.0f} times faster")
        OUT.write_text(json.dumps(out, indent=1))
    elif sys.argv[1:] == ["judge"]:
        out = json.loads(OUT.read_text()); J = importlib.import_module("06_ring_judge"); rows, X, Y = load([J.PULLS]); n = len({q["job"] for q in rows})
        if "judge" in out or n != J.JOBS:
            sys.exit(f"already judged: {OUT}" if "judge" in out else f"{n} of {J.JOBS} jobs are in")
        r = out["judge"] = say("unseen potters, fresh pulls", score(X, Y, np.array([q["ok"] for q in rows]), M.load()))
        r["pass"] = bool(r["outline_cm"] <= .05 and r["outline_cm"] <= r["pull_moves_cm"] / 3 and r["height_cm"] <= .1 and r["balanced"] >= .75 and out["times_faster"] >= 100); print("PASS" if r["pass"] else "FAIL"); OUT.write_text(json.dumps(out, indent=1))
    else:
        sys.exit(__doc__)
