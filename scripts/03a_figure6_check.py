"""Does our stress model reproduce Gandon et al. 2011? Peak own-weight stress of their thrown pots and model shapes.

thrown: mean finished outline of the French potters in Throw-Bench, against the black bars of Figure 6 (measured from the image).
model:  outlines taken from the vector lines of Figure 4, against Table 1. The stress rule was fixed before these were run.
Walls are their Table 2, used as printed and then thinned so the pot's mass equals the clay the potter was given.
Writes data/outputs/03a_figure6.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clay_profile import bench  # noqa: E402
from src.wheel import stress as S  # noqa: E402

if __name__ == "__main__":
    ref = ROOT / "data/reference"
    black = json.loads((ref / "gandon2011_figure6.json").read_text()); model = json.loads((ref / "gandon2011_models.json").read_text())
    t = bench.throws(bench.load()); t = t[t.community == "French"]; rows = []
    for (shape, kg), w in S.WALL.items():
        k = f"{shape} {kg}"; g = t[(t["shape"] == shape) & (t.clay_kg == kg)]; m = model[k]
        for kind, r, h, paper in (("thrown", np.mean(np.stack(g.r_cm_to), 0) / 100, g.height_cm_to.mean() / 100, black[k]),
                                  ("model", np.array(m["r_mm"]) / 1000, m["height_mm"] / 1000, m["table1_kpa"])):
            fl, wall = w[0] / 1000, np.array(w[1:]) / 1000; s = S.fit_wall(r, h, wall, fl, kg)
            a, b, c = (S.peak(r, h, wall, fl, q, paper=p)[0] / 1e3 for q, p in ((1, True), (s, True), (s, False)))
            rows.append(dict(kind=kind, shape=shape, kg=kg, paper=paper, printed_wall=round(a, 2), true_mass_wall=round(b, 2),
                             true_mass_full_vm=round(c, 2), wall_scale=round(s, 3)))
    d = pd.DataFrame(rows).sort_values(["kind", "shape", "kg"]); print(d.to_string(index=False))
    for kind, g in d.groupby("kind"):
        for c in ("printed_wall", "true_mass_wall", "true_mass_full_vm"):
            e = (g[c] / g.paper - 1).abs()
            print(f"{kind:7}{c:18} rank corr {g[c].corr(g.paper, 'spearman'):.2f}, median error {e.median():.0%}, worst {e.max():.0%}")
    (ROOT / "data/outputs/03a_figure6.json").write_text(json.dumps(rows, indent=1))
