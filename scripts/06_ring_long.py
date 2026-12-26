"""MuJoCo pulls from the middle of throws, for the ring model (its first data never went past three pulls in a row, see PLAN.md log, step 6).

Each job starts at a random step of a random training throw and works towards that throw's next outlines for up to 30 pulls, with the base rule after every
pull, as in 03b_real_clay.py. Pull size, gap and low start are drawn afresh for every pull. Same line format as 06_ring_data.py. The three judging potters are never drawn.
Every pull is saved, so stop and start freely. Usage: python scripts/06_ring_long.py [processes] [first job] [last job]
"""
import importlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.clay_profile import bench  # noqa: E402
from src.wheel.pot import outline_error  # noqa: E402

D = importlib.import_module("06_ring_data"); OUT = ROOT / "data/outputs/06_ring_long.jsonl"; SAVE = ROOT / "data/outputs/06_long_state"
PULLS, PER_TARGET = 30, 12
EARLY = 40       # jobs from here on start in the first three steps, where a throw spends most of its pulls (thick clay, big moves)


def job(j):
    d = bench.load("train"); d = d[~d.potter.isin(D.CHECK)].sort_values(["throw_id", "step"]); q = d[(d.step < d.n_steps - 1) & (d.step <= (2 if j >= EARLY else 99))]; q = q.iloc[np.random.default_rng([7, j]).integers(len(q))]
    goals = [(x.r_cm / 100, x.height_cm / 100) for x in d[(d.throw_id == q.throw_id) & (d.step > q.step)].itertuples()]
    p = D.new_pot(q.r_cm / 100, q.height_cm / 100, q["shape"], q.clay_kg); save = SAVE / f"{j}.pkl"; out, g, n, idle, best = [], 0, 0, 0, np.inf
    if save.exists():
        p.W, out, g, n, idle, best = pickle.loads(save.read_bytes())
    while len(out) < PULLS and g < len(goals) and not (out and not out[-1]["ok"]):
        k = len(out); rng = np.random.default_rng([7, j, k]); r, h = goals[g]; grow, gap = int(rng.choice([1, 2, 4], p=[.5, .3, .2])), float(rng.uniform(.7, 1.05))
        low = .004 if (p.low_share() - p.low_share(r, h) > .05) != (rng.random() < .2) else None      # the script's rule, flipped one time in five
        r0, h0 = p.outline(); mean = lambda r, h: p.wall(r, h, np.linspace(p.floor, h, 50)).mean()
        f = 1 / max(1, np.abs(r0 - r).max() / .004 / grow, abs(np.log(mean(r0, h0) / mean(r, h))) / .15 / grow); aim = r0 + (r - r0) * f, h0 + (h - h0) * f
        a, p.fmax, t0, s0 = D.section(p), 0.0, p.wall_s, p.sim_s; ok = bool(p.trace(*aim, gap=gap, low=low)); b = D.section(p); fine = np.isfinite(b).all()
        out.append(dict(job=j, pull=k, potter=q.potter, shape=q["shape"], kg=float(q.clay_kg), throw_id=int(q.throw_id), step=int(q.step), goal=int(q.step) + 1 + g, grow=grow, gap=gap, low=low,
                        aim_r=np.round(aim[0], 6).tolist(), aim_h=float(aim[1]), before=np.round(a, 6).tolist(), after=np.round(b, 6).tolist() if fine else None,
                        ok=ok, fmax=round(float(p.fmax), 1), wobble=float(p.wobble()) if fine else None, sim_s=round(p.sim_s - s0, 3), cpu_s=round(p.wall_s - t0, 1)))
        if ok:
            p.narrow_foot(); e = outline_error(*p.outline(), r, h); n += 1; idle = 0 if best - e >= .0002 else idle + 1; best = min(best, e)
            if e < .0015 or idle == 2 or n == PER_TARGET:
                g, n, idle, best = g + 1, 0, 0, np.inf
        tmp = save.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps((p.W, out, g, n, idle, best))); tmp.replace(save)
    return out


if __name__ == "__main__":
    n, a, b = (int(x) for x in (sys.argv[1:4] + ["4", "0", "40"][len(sys.argv) - 1:])); SAVE.mkdir(exist_ok=True)
    done = {json.loads(s)["job"] for s in OUT.read_text().splitlines()} if OUT.exists() else set(); os.chdir(ROOT / "data/outputs"); t = time.time()
    with ProcessPoolExecutor(n, max_tasks_per_child=1) as ex:
        for f in as_completed([ex.submit(job, j) for j in range(a, b) if j not in done]):
            rows = f.result()
            with OUT.open("a") as o:
                o.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"{time.time() - t:.0f}s", rows[0]["job"], rows[0]["shape"], rows[0]["kg"], len(rows), "pulls", "held" if rows[-1]["ok"] else "collapsed", flush=True)
