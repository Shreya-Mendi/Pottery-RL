"""Step 4 numbers, from data/outputs/04_stress.parquet and the training outlines. Definitions: PLAN.md log, written before the first run.

Every average goes shape type -> potter -> group, so a potter with more outlines does not count more.
Writes data/outputs/04_report.json and 04_tolerance.csv.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clay_profile import bench  # noqa: E402
from src.wheel.pot import outline_error  # noqa: E402
from src.wheel.stress import YIELD  # noqa: E402

CELL = ["shape", "clay_kg"]; Q = np.linspace(0, 1, 11); OUT = ROOT / "data/outputs"


def tolerance():
    t = bench.throws(bench.load("train")); rows = []
    for (p, c, s, kg), g in t.groupby(["potter", "community", *CELL]):
        e = [outline_error(a.r_cm_to, a.height_cm_to, b.r_cm_to, b.height_cm_to) for a, b in combinations(list(g.itertuples()), 2)]
        rows.append(dict(potter=p, community=c, shape=s, clay_kg=kg, repeats=len(g), tolerance_cm=np.median(e), worst_pair_cm=max(e)))
    return pd.DataFrame(rows)


def by_potter(x, col):
    return x.groupby(["community", "potter", *CELL])[col].mean().groupby(["community", "potter"]).mean()


def boot(v, n=10000):
    v = np.asarray(v); m = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(1)
    return dict(mean=v.mean(), lo=np.quantile(m, .025), hi=np.quantile(m, .975))


def perm(v):
    """Exact permutation test: between-community spread of potter means, over all ways to deal 12 potters into groups of 6, 3 and 3."""
    x, c = v.values, v.index.get_level_values(0); idx = set(range(len(x)))
    stat = lambda gs: sum(len(g) * (x[list(g)].mean() - x.mean()) ** 2 for g in gs)
    real = [tuple(np.flatnonzero(c == k)) for k in ("French", "Multani", "Prajapati")]; assert [len(g) for g in real] == [6, 3, 3]
    s = [stat((a, b, tuple(idx - set(a) - set(b)))) for a in combinations(sorted(idx), 6) for b in combinations(sorted(idx - set(a)), 3)]
    return float(np.mean(np.array(s) >= stat(real) - 1e-12))


def per_throw(d, col):
    rows = []
    for k, g in d.groupby(["throw_id", "community", "potter", *CELL]):
        p = g[g.route == "potter"].sort_values("step"); v, f = p[col].values / YIELD, p.progress.values; e = g[g.route == "even"][col].values / YIELD
        i = v.argmax(); rise = v[i] - v[0]; at = np.interp(2 / 3, f, np.maximum.accumulate(v))
        rows.append(dict(zip(["throw_id", "community", "potter", *CELL], k), first=v[0], highest=v[i], last=v[-1], highest_at=f[i], drop_at_end=v[i] - v[-1],
                         late_rise=(v[i] - at) / rise if rise > .02 else np.nan, between_max=v[1:-1].max(), even_max=e.max(),
                         between_mean=v[1:-1].mean(), even_mean=e.mean(), **{f"q{j}": np.interp(q, f, v) for j, q in enumerate(Q)}))
    r = pd.DataFrame(rows); r["max_diff"] = r.between_max - r.even_max; r["mean_diff"] = r.between_mean - r.even_mean
    return r


if __name__ == "__main__":
    t = tolerance(); t.to_csv(OUT / "04_tolerance.csv", index=False, float_format="%.4f")
    print(t.pivot_table(index="community", columns=CELL, values="tolerance_cm", aggfunc="mean").round(2).to_string())
    print("tolerance cm: median %.2f, range %.2f to %.2f" % (t.tolerance_cm.median(), t.tolerance_cm.min(), t.tolerance_cm.max()))
    rep = dict(tolerance_cm=t.tolerance_cm.describe().to_dict())
    if (OUT / "04_stress.parquet").exists():
        d = pd.read_parquet(OUT / "04_stress.parquet"); print(len(d), "shapes; missing", int(d.main.isna().sum()), "; largest wall scale", d.scale.max())
        for col in ("main", "even", "table", "spin", "main_coarse"):
            r = per_throw(d, col); o = {}
            print(f"\n== {col}: throws over 18 kPa: {(r.highest > 1).sum()} of {len(r)}; highest share, worst throw {r.highest.max():.2f}")
            for c in ("first", "highest", "last", "highest_at", "drop_at_end", "late_rise", "between_max", "even_max", "max_diff", "mean_diff"):
                v = by_potter(r, c); g = v.groupby("community").mean(); o[c] = dict(boot(v), communities=g.to_dict(), p_communities=perm(v), potters_above_zero=int((v > 0).sum()))
                print(f"{c:12} {o[c]['mean']:.3f} [{o[c]['lo']:.3f}, {o[c]['hi']:.3f}]  " + "  ".join(f"{k} {x:.3f}" for k, x in g.items()) + f"  p {o[c]['p_communities']:.3f}  >0: {o[c]['potters_above_zero']}/12")
            o["by_form"] = {f"{s} {k}": x for (s, k), x in r.groupby([*CELL, "potter"]).highest.mean().groupby(CELL).mean().items()}
            o["max_diff_by_form"] = {f"{s} {k}": x for (s, k), x in r.groupby([*CELL, "potter"]).max_diff.mean().groupby(CELL).mean().items()}
            o["curve"] = {k: [float(by_potter(r[r.community == k] if k != "all" else r, f"q{j}").mean()) for j in range(11)] for k in ("all", "French", "Multani", "Prajapati")}
            print({k: round(x, 2) for k, x in o["by_form"].items()}); print({k: round(x, 3) for k, x in o["max_diff_by_form"].items()}); print(np.round(o["curve"]["all"], 2)); rep[col] = o
    (OUT / "04_report.json").write_text(json.dumps(rep, indent=1, default=float))
