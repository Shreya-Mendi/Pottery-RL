"""Random pulls in MuJoCo, to fit and test the ring model (src/wheel/ring.py). What is varied and why: PLAN.md log, step 6.

Each job builds a pot from a real training outline and makes up to three pulls. Every pull is one line in data/outputs/06_ring_data.jsonl:
the wall before and after (mean over the pot's turn: [inner, outer] x levels x [r, z], m), the target outline, the settings, and whether it held.
Stop and start freely; finished jobs are skipped. Usage: python scripts/06_ring_data.py [processes] [first job] [last job]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clay_profile import bench  # noqa: E402
from src.wheel import stress as S  # noqa: E402
from src.wheel.pot import Pot  # noqa: E402
from src.wheel.scene import Clay  # noqa: E402

OUT = ROOT / "data/outputs/06_ring_data.jsonl"
CHECK = [str(np.random.default_rng(6).choice(p)) for p in (["French1", "French2", "French4", "French7", "French8", "French9"], ["Multani2", "Multani5", "Multani6"],
                                                         ["Prajapati1", "Prajapati2", "Prajapati4"])]      # judged on these three, never fitted
JUDGE = 120      # the judging potters are only drawn in jobs below this; later jobs add fitting data


def new_pot(r, h, shape, kg, cls=Pot):
    """The pot exactly as in 03b_real_clay.py. r in m."""
    w = S.WALL[shape, kg]
    return cls(r, h, kg, Clay(yield_stress=18e3, young=S.YOUNG, poisson=S.POISSON, density=S.RHO), n_theta=24, cell=.012, force=200, kp=2e4,
               floor=w[0] / 1000, profile=np.array(w[1:]) / 1000, slow_from=.06)


def section(p):
    return np.stack([np.hypot(p.W[..., 0], p.W[..., 1]).mean(0), p.W[..., 2].mean(0)], -1)


def draw(j, d):
    """The random stream of job j and the training step it starts from. The first draw decides the potter."""
    rng = np.random.default_rng([6, j]); q = d[d.step < d.n_steps - 1]; return rng, q.iloc[rng.integers(len(q))]


def job(j):
    d = bench.load("train").sort_values(["throw_id", "step"]); rng, q = draw(j, d)
    t = d[(d.throw_id == q.throw_id) & (d.step == min(q.step + rng.integers(1, 4), q.n_steps - 1))].iloc[0]; r, h = t.r_cm / 100, t.height_cm / 100
    p = new_pot(q.r_cm / 100, q.height_cm / 100, q["shape"], q.clay_kg); out = []
    for k in range(3):
        grow, gap, low = int(rng.choice([1, 2, 4, 8])), float(rng.uniform(.6, 1.1)), [None, .004][rng.integers(2)]
        r0, h0 = p.outline(); mean = lambda r, h: p.wall(r, h, np.linspace(p.floor, h, 50)).mean()
        f = 1 / max(1, np.abs(r0 - r).max() / .004 / grow, abs(np.log(mean(r0, h0) / mean(r, h))) / .15 / grow); aim = r0 + (r - r0) * f, h0 + (h - h0) * f
        a, p.fmax, t0, s0 = section(p), 0.0, p.wall_s, p.sim_s; ok = bool(p.trace(*aim, gap=gap, low=low)); b = section(p)
        out.append(dict(job=j, pull=k, potter=q.potter, shape=q["shape"], kg=float(q.clay_kg), throw_id=int(q.throw_id), step=int(q.step), grow=grow, gap=gap, low=low,
                        aim_r=np.round(aim[0], 6).tolist(), aim_h=float(aim[1]), before=np.round(a, 6).tolist(), after=np.round(b, 6).tolist() if np.isfinite(b).all() else None,
                        ok=ok, fmax=round(float(p.fmax), 1), wobble=float(p.wobble()) if np.isfinite(b).all() else None, sim_s=round(p.sim_s - s0, 3), cpu_s=round(p.wall_s - t0, 1)))
        if not ok:
            break
        if rng.random() < .5:
            p.narrow_foot()
    return out


if __name__ == "__main__":
    n, a, b = (int(x) for x in (sys.argv[1:4] + ["4", "0", "200"][len(sys.argv) - 1:]))
    done = {json.loads(s)["job"] for s in OUT.read_text().splitlines()} if OUT.exists() else set(); d = bench.load("train").sort_values(["throw_id", "step"]); os.chdir(ROOT / "data/outputs"); t = time.time()
    with ProcessPoolExecutor(n, max_tasks_per_child=8) as ex:
        for f in as_completed([ex.submit(job, j) for j in range(a, b) if j not in done and (j < JUDGE or draw(j, d)[1].potter not in CHECK)]):
            rows = f.result()
            with OUT.open("a") as o:
                o.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"{time.time() - t:.0f}s", [(r["job"], r["shape"], r["kg"], r["grow"], round(r["gap"], 2), r["ok"], r["cpu_s"]) for r in rows], flush=True)
