"""Step 4 check: is the potters' extra stress over evenly spaced steps real, or just bumps in the traced outlines?

Blending two outlines averages their bumps away, which could make evenly spaced shapes look safer. Here every outline, of both routes, is
first replaced by a smooth curve (degree 6 in height), and the comparison is repeated on one trial of each potter, form and mass.
Usage: python scripts/04_bump_check.py [processes]. Writes data/outputs/04_bump_check.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clay_profile import bench  # noqa: E402
from src.wheel import stress as S  # noqa: E402

U = np.linspace(0, 1, 51)


def smooth(r):
    return np.polynomial.chebyshev.chebval(2 * U - 1, np.polynomial.chebyshev.chebfit(2 * U - 1, r, 6))


def one(g):
    a, b, n = g.iloc[0], g.iloc[-1], len(g); w = np.array(S.WALL[a["shape"], a.clay_kg]) / 1000; fl, tab = w[0], w[1:]; v = {k: [] for k in ("potter raw", "even raw", "potter smooth", "even smooth")}

    def st(r, h):
        r, h = np.asarray(r) / 100, h / 100; c = np.clip(2 - S.fit_wall(r, h, tab, fl, a.clay_kg), 0, 1); q = c * tab + (1 - c) * tab.mean()
        return S.peak(r, h, q, fl, S.fit_wall(r, h, q, fl, a.clay_kg), size=.002)[0] / S.YIELD
    hp, he = [], []
    for i in range(1, n - 1):
        q = g.iloc[i]; f = i / (n - 1); r, h = a.r_cm + f * (b.r_cm - a.r_cm), a.height_cm + f * (b.height_cm - a.height_cm)
        v["potter raw"].append(st(q.r_cm, q.height_cm)); v["potter smooth"].append(st(smooth(q.r_cm), q.height_cm))
        v["even raw"].append(st(r, h)); v["even smooth"].append(st(smooth(r), h)); hp.append(q.height_cm); he.append(h)
    return dict(potter=a.potter, community=a.community, shape=a["shape"], clay_kg=a.clay_kg, taller_cm=np.mean(np.array(hp) - he),
                **{f"{k} max": max(x) for k, x in v.items()}, **{f"{k} mean": np.mean(x) for k, x in v.items()})


if __name__ == "__main__":
    d = bench.load("train").sort_values(["throw_id", "step"]); t = d.groupby(["potter", "shape", "clay_kg"]).throw_id.min()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        r = pd.DataFrame(ex.map(one, [d[d.throw_id == i] for i in t])); out = dict(throws=len(r))
    rng = np.random.default_rng(0)
    for kind in ("raw", "smooth"):
        for s in ("max", "mean"):
            x = (r[f"potter {kind} {s}"] - r[f"even {kind} {s}"]).groupby(r.potter).mean().values; m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
            out[f"{kind} {s} diff"] = [float(x.mean()), *map(float, np.quantile(m, [.025, .975])), int((x > 0).sum())]
    out["taller_cm"] = float(r.groupby("potter").taller_cm.mean().mean())
    print(json.dumps(out, indent=1)); (ROOT / "data/outputs/04_bump_check.json").write_text(json.dumps(out, indent=1))
