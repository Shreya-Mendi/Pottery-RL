"""Step 4: how close do potters' in-between shapes come to collapsing under their own weight? Training potters only, no training.

Peak own-weight stress (src/wheel/stress.py) of every outline, and of evenly spaced shapes between the same first and last outline (route b).
Definitions were written in PLAN.md before this was first run. Fingers are not included. Wall thickness is assumed, so three walls are compared.
Writes data/outputs/04_stress.parquet (one row per shape). 04_report.py turns it into numbers.
Usage: python scripts/04_stress_routes.py [processes]
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clay_profile import bench  # noqa: E402
from src.wheel import stress as S  # noqa: E402

RPM, SLOW_FROM = 150, .06


def walls(r, h, shape, kg):
    """Wall (bottom, middle, top) and floor for each assumption, thinned or thickened to the pot's mass."""
    w = np.array(S.WALL[shape, kg]) / 1000; fl, tab = w[0], w[1:]; even = np.full(3, tab.mean())
    b = np.clip(2 - S.fit_wall(r, h, tab, fl, kg), 0, 1)          # 1 = finished-pot ratio, 0 = even wall (still twice as thick)
    return fl, dict(main=b * tab + (1 - b) * even, even=even, table=tab)


def shape_stress(job):
    r, h, shape, kg = job; fl, W = walls(r, h, shape, kg); out = {}
    for name, w in W.items():
        k = S.fit_wall(r, h, w, fl, kg); size = .001 if name == "main" else .002
        v, p = S.peak(r, h, w, fl, k, size=size); out[name] = v
        if name == "main":
            om = RPM * 2 * np.pi / 60 * min(1, SLOW_FROM / r.max())
            out |= dict(peak_at=p[1] / h, scale=k, main_coarse=S.peak(r, h, w, fl, k, size=.002)[0], spin=S.peak(r, h, w, fl, k, omega=om, size=.002)[0])
    return out


if __name__ == "__main__":
    d = bench.load("train").sort_values(["throw_id", "step"]); assert set(d.split) == {"train"}
    meta, jobs = [], []
    for tid, g in d.groupby("throw_id"):
        a, b, n = g.iloc[0], g.iloc[-1], len(g)
        base = dict(throw_id=tid, potter=a.potter, community=a.community, shape=a["shape"], clay_kg=a.clay_kg, trial=a.trial, n_steps=n)
        for i, q in enumerate(g.itertuples()):
            f = i / (n - 1)
            for route, r, h in (("potter", q.r_cm, q.height_cm), ("even", a.r_cm + f * (b.r_cm - a.r_cm), a.height_cm + f * (b.height_cm - a.height_cm))):
                if route == "even" and i in (0, n - 1):
                    continue                                       # same shape as the potter's
                meta.append(dict(base, route=route, step=i, progress=f, height_cm=h)); jobs.append((np.asarray(r) / 100, h / 100, a["shape"], a.clay_kg))
    t = time.time(); out = []
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        for i, o in enumerate(ex.map(shape_stress, jobs, chunksize=20)):
            out.append(o)
            if i % 1000 == 0:
                print(f"{time.time() - t:.0f}s {i} of {len(jobs)}", flush=True)
    pd.concat([pd.DataFrame(meta), pd.DataFrame(out)], axis=1).to_parquet(ROOT / "data/outputs/04_stress.parquet")
    print("done", len(jobs))
