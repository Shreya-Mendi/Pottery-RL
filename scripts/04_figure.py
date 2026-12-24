"""Step 4 figure: potters against evenly spaced steps, stress and height through the throw. Training potters. Needs 04_stress.parquet."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"; COL = {"potter": "#257de0", "even": "#f47230"}; Q = np.linspace(0, 1, 11)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})
d = pd.read_parquet(ROOT / "data/outputs/04_stress.parquet"); d["share"] = d.main / 180.0       # percent of 18 kPa
ends = d[(d.route == "potter") & d.progress.isin([0, 1])].assign(route="even"); d = pd.concat([d, ends])   # both routes share first and last shape


def curves(col):
    rows = []
    for (route, t, p, s, k), g in d.groupby(["route", "throw_id", "potter", "shape", "clay_kg"]):
        g = g.sort_values("progress"); rows.append((route, p, s, k, *np.interp(Q, g.progress, g[col])))
    r = pd.DataFrame(rows, columns=["route", "potter", "shape", "kg", *range(11)])
    return r.groupby(["route", "potter", "shape", "kg"]).mean().groupby(["route", "potter"]).mean()


fig, ax = plt.subplots(1, 2, figsize=(10, 4.3)); rng = np.random.default_rng(0)
for a, col, title in ((ax[0], "share", "Own-weight stress, % of the clay's 18 kPa limit"), (ax[1], "height_cm", "Height, cm")):
    c = curves(col); print(col, c.groupby("route").mean().round(1).to_string())
    for route, name, dy in (("potter", "Potters", 1), ("even", "Evenly spaced", -1)):
        v = c.loc[route].values; b = v[rng.integers(0, len(v), (5000, len(v)))].mean(1); lo, hi = np.quantile(b, [.025, .975], 0); m = v.mean(0)
        a.fill_between(100 * Q, lo, hi, color=COL[route], alpha=.13, lw=0); a.plot(100 * Q, m, color=COL[route], lw=2, label=name)
        a.annotate(name, (50, m[5]), xytext=(0, 26 * dy), textcoords="offset points", ha="center", va="center", fontsize=9.5)
    a.set_title(title, loc="left", fontsize=10.5); a.set_xlabel("progress through the throw, % of steps"); a.set_ylim(0); a.set_xlim(0, 100)
    a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0)
    for k in ("top", "right", "left"):
        a.spines[k].set_visible(False)
ax[1].legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle("Potters go tall early, and carry more stress mid-throw than evenly spaced steps would", x=.02, ha="left", fontsize=12)
fig.text(.02, .015, "475 throws, 12 training potters. Bands: 95% bootstrap over potters. Standing pot only, no fingers or spin; wall thickness is estimated.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, .04, 1, .97)); fig.savefig(ROOT / "data/outputs/04_stress.png", dpi=200)
