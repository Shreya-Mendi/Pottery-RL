"""The real-pot check again, with clay values and walls from Gandon et al. 2011 (see src/wheel/stress.py).

The same 40 moves and 8 throws as 03_real_pot_check.py. Default: 18 kPa (the measured yield) on a wheel that slows once the pot is
wider than 6 cm, keeping its surface speed (about 50 rpm at 18 cm). Add "all" for 15 and 21 kPa (their +/-15%) and a fixed 150 rpm.
The fingers replan every pull from the clay's actual shape (Pot.pull) and pinch 10% tighter than the target wall. Stiffer fingers
collapse the pots (03c_finger_check.py), and so did tightening the pinch further when a pull stalls (2 of 8 cases, see PLAN.md log).
Pulls start gentle and push harder only when the clay barely responds, and the base may narrow (Pot.pull: low, adapt, foot).
Each result is a line in data/outputs/03b_real_clay.jsonl; moves inside a throw also go to 03b_progress.jsonl.
Takes hours; stop and start freely: finished jobs are skipped, and a throw carries on from its last finished move (03b_state/).
Single moves run first, because the pass mark is on them.
Usage: python scripts/03b_real_clay.py [processes] [all]
"""
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clay_profile import bench  # noqa: E402
from src.wheel import stress as S  # noqa: E402
from src.wheel.pot import Pot, outline_error  # noqa: E402
from src.wheel.scene import Clay  # noqa: E402

OUT = ROOT / "data/outputs/03b_real_clay.jsonl"
SEED, N, SLOW_FROM, KP, GAP, PASSES = 0, 40, .06, 2e4, .9, 60
PULL = dict(low=.004, adapt=True, foot=True)      # the version that passed all ten cases of 03d_stop_rule_check.py
STATE = ("W", "steps", "wall_s", "sim_s", "fmax")


def pot(r, h, shape, kg, ys, slow):
    w = S.WALL[shape, kg]
    return Pot(np.asarray(r) / 100, h / 100, kg, Clay(yield_stress=ys, young=S.YOUNG, poisson=S.POISSON, density=S.RHO), n_theta=24, cell=.012,
               force=200, kp=KP, floor=w[0] / 1000, profile=np.array(w[1:]) / 1000, slow_from=SLOW_FROM if slow else None)


def err(p, r, h):
    a, b = p.outline(); return round(outline_error(a * 100, b * 100, r, h), 3)


def thinnest(p, r, h):
    zz, now = p.wall_now(); return round(float((now / p.wall(np.asarray(r) / 100, h / 100, zz * h / 100 / zz[-1])).min()), 2)


def state(p):
    r, h = p.outline()
    return dict(h_got=round(100 * h, 1), r_got=np.round(100 * r, 2).tolist(), wobble=round(100 * p.wobble(), 2), fmax=round(float(p.fmax)),
                sim_s=round(p.sim_s, 1), cpu_s=round(p.wall_s))


def move(i, ys, slow):
    q = bench.moves(bench.load("train")).iloc[i]; p = pot(q.r_cm_from, q.height_cm_from, q["shape"], q.clay_kg, ys, slow)
    e0 = err(p, q.r_cm_to, q.height_cm_to); ok, n = p.pull(q.r_cm_to / 100, q.height_cm_to / 100, PASSES, gap=GAP, **PULL)
    return dict(shape=q["shape"], kg=q.clay_kg, step=int(q.step), potter=q.potter, ok=ok, passes=n, h_from=round(q.height_cm_from, 1),
                h_to=round(q.height_cm_to, 1), err_before=e0, err_after=err(p, q.r_cm_to, q.height_cm_to),
                thinnest=thinnest(p, q.r_cm_to, q.height_cm_to), **state(p))


def throw(name, ys, slow):
    shape, kg = name.split(); kg = float(kg)
    d = bench.load("train"); d = d[(d["shape"] == shape) & (d.clay_kg == kg)]
    c = d.groupby("throw_id").n_steps.first().sort_values(kind="stable"); g = d[d.throw_id == c.index[len(c) // 2]]
    q, last = g.iloc[0], g.iloc[-1]; p = pot(q.r_cm, q.height_cm, shape, kg, ys, slow); e0 = err(p, last.r_cm, last.height_cm); log, ok = [], True
    save = OUT.with_name("03b_state") / f"{name} {ys:.0f} {slow}.pkl".replace(" ", "_"); save.parent.mkdir(exist_ok=True)
    if save.exists():                             # between moves the wall grid and these counters are the pot's whole state
        old, log = pickle.loads(save.read_bytes()); vars(p).update(old)
    for _, q in g.iloc[1 + len(log):].iterrows():
        ok, n = p.pull(q.r_cm / 100, q.height_cm / 100, PASSES, gap=GAP, **PULL)
        log.append(dict(step=int(q.step), ok=ok, passes=n, h_to=round(q.height_cm, 1), err=err(p, q.r_cm, q.height_cm),
                        thinnest=thinnest(p, q.r_cm, q.height_cm), **state(p)))
        with OUT.with_name("03b_progress.jsonl").open("a") as o:
            o.write(json.dumps(dict(key=name, yield_pa=ys, slow=slow, moves=len(g) - 1, **log[-1])) + "\n")
        if not ok:
            break
        tmp = save.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(({k: getattr(p, k) for k in STATE}, log))); tmp.replace(save)
    return dict(throw_id=int(last.throw_id), shape=shape, kg=kg, ok=ok, moves_done=len(log) - (not ok), moves=len(g) - 1, h_from=round(g.iloc[0].height_cm, 1),
                h_to=round(last.height_cm, 1), err_before=e0, err_after=err(p, last.r_cm, last.height_cm), log=log, **state(p))


def run(kind, key, ys, slow):
    return dict(kind=kind, key=key, yield_pa=ys, slow=slow, **(move if kind == "move" else throw)(key, ys, slow))


if __name__ == "__main__":
    rows = [int(i) for i in np.random.default_rng(SEED).choice(len(bench.moves(bench.load("train"))), N, replace=False)]
    names = [f"{s} {k}" for k in (2.25, .75) for s in ("cylinder", "bowl", "sphere", "vase")]
    done = {(r["kind"], r["key"], r["yield_pa"], r["slow"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    jobs = []
    for ys, s in ((18e3, True), *(((18e3, False), (15e3, True), (21e3, True), (15e3, False), (21e3, False)) if "all" in sys.argv else ())):
        jobs += [("move", i, ys, s) for i in rows] + [("throw", k, ys, s) for k in names]
    jobs = [j for j in jobs if j not in done]; os.chdir(ROOT / "data/outputs"); t = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8, max_tasks_per_child=8) as ex:
        for f in as_completed([ex.submit(run, *j) for j in jobs]):
            r = f.result()
            with OUT.open("a") as o:
                o.write(json.dumps(r) + "\n")
            print(f"{time.time() - t:.0f}s", {k: v for k, v in r.items() if k not in ("log", "r_got")}, flush=True)
