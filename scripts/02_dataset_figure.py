"""Look at Throw-Bench: how one pot grows, and the typical final pot per community."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clay_profile import bench  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("b", ["#b5d3f5", "#257de0", "#0c3a70"])
COMM = {"French": "#257de0", "Multani": "#f47230", "Prajapati": "#00b894"}
SHAPES = ["cylinder", "bowl", "sphere", "vase"]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})

df = bench.load(); big = df[df.clay_kg == 2.25]
fig, ax = plt.subplots(2, 4, figsize=(11, 7.4), sharex=True, sharey=True)
for j, s in enumerate(SHAPES):
    # the throw with the middle number of outlines for this shape, from the training potters only
    c = big[(big["shape"] == s) & (big.split == "train")].groupby("throw_id").n_steps.first().sort_values(kind="stable")
    g = big[big.throw_id == c.index[len(c) // 2]]; a = ax[0, j]
    for _, q in g.iterrows():
        f = q.step / (q.n_steps - 1); ends = q.step in (0, q.n_steps - 1)
        z = np.linspace(0, q.height_cm, bench.N_LEVELS)
        a.plot(q.r_cm, z, color=BLUES(f), lw=2.2 if ends else 1)
        a.plot(-q.r_cm, z, color=BLUES(f), lw=2.2 if ends else 1)
        if ends:
            a.annotate("start" if q.step == 0 else "final", (0, q.height_cm), ha="center", va="bottom", fontsize=8, color=MUTED)
    a.set_title(f"{s}\n{g.potter.iloc[0]}, trial {g.trial.iloc[0]}, {len(g)} outlines", fontsize=9)
    a = ax[1, j]; t = bench.throws(big[big["shape"] == s])
    for name, col in COMM.items():
        q = t[t.community == name]
        z = np.linspace(0, q.height_cm_to.median(), bench.N_LEVELS); r = np.median(np.stack(q.r_cm_to), 0)
        a.plot(r, z, color=col, lw=2, label=f"{name}"); a.plot(-r, z, color=col, lw=2)
    a.set_title(f"{s}, {len(t)} pots", fontsize=9)
for a in ax.ravel():
    a.set_aspect("equal"); a.grid(color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0)
    for k in ("top", "right"):
        a.spines[k].set_visible(False)
ax[1, 3].legend(frameon=False, fontsize=8, loc="upper right")
for a in ax[:, 0]:
    a.set_ylabel("height (cm)")
for a in ax[1]:
    a.set_xlabel("radius (cm)")
fig.suptitle("2.25 kg pots.  Top: one throw per shape, light to dark over time.  Bottom: median final outline by community.",
             x=.02, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(ROOT / "data/outputs/02_dataset.png", dpi=130)
