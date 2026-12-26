"""MuJoCo pulls from the shapes the ring model itself gets to, so that it can be refitted where it really goes (PLAN.md log, step 6).

pick: the ring model throws random training throws with the step 3 script (03b_real_clay.py: same settings), and a few of each throw's pulls are noted down:
      the wall before the pull and exactly what the script asked for. Writes data/outputs/06_ring_visit_<round>.json.
run:  MuJoCo makes those pulls. One line each in data/outputs/06_ring_visit.jsonl, same format as 06_ring_data.jsonl.
The three judging potters are never drawn. Stop and start freely; finished pulls are skipped.
Usage: python scripts/06_ring_visit.py pick <round> [throws per kind of pot] [pulls per throw]
       python scripts/06_ring_visit.py run <round> [processes]
"""
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.clay_profile import bench  # noqa: E402

D = importlib.import_module("06_ring_data"); OUT = ROOT / "data/outputs/06_ring_visit.jsonl"
KINDS = [(s, k) for k in (.75, 2.25) for s in ("cylinder", "bowl", "sphere", "vase")]


def drive(g):
    """One throw by the ring model. Collapse calls are noted but do not stop it. Returns what every pull started from and was asked."""
    from src.wheel.ring_pot import RingPot
    B = importlib.import_module("03b_real_clay"); q = g.iloc[0]; p = D.new_pot(q.r_cm / 100, q.height_cm / 100, q["shape"], q.clay_kg, cls=RingPot); trace, log = p.trace, []
    def noted(r, h, gap=1.0, low=None):
        a = p.section(); trace(r, h, gap=gap, low=low)
        log.append(dict(potter=q.potter, shape=q["shape"], kg=float(q.clay_kg), throw_id=int(q.throw_id), step=step, n=len(log), gap=gap, low=low, aim_r=np.round(r, 6).tolist(), aim_h=float(h),
                        wall=np.round(a, 6).tolist(), risk=round(p.risk, 3))); return True
    p.trace = noted
    for t in g.iloc[1:].itertuples():
        step = int(t.step); p.pull(t.r_cm / 100, t.height_cm / 100, B.PASSES, gap=B.GAP, **B.PULL)
    return log


def pick(n, throws, pulls):
    d = bench.load("train"); d = d[~d.potter.isin(D.CHECK)].sort_values(["throw_id", "step"]); rng = np.random.default_rng([8, n]); out = []
    for s, k in KINDS:
        ids = d[(d["shape"] == s) & (d.clay_kg == k)].throw_id.unique()
        for i in rng.choice(ids, min(throws, len(ids)), replace=False):
            log = drive(d[d.throw_id == i]); out += [log[j] for j in sorted(rng.choice(len(log), min(pulls, len(log)), replace=False))]
        print(s, k, len(out), "pulls picked", flush=True)
    out = [out[j] for j in rng.permutation(len(out))]; (OUT.parent / f"06_ring_visit_{n}.json").write_text(json.dumps([dict(job=1000 * n + j, pull=0, **q) for j, q in enumerate(out)]))


def job(q):
    p = D.new_pot(np.array(q["aim_r"]), q["aim_h"], q["shape"], q["kg"]); r, z = np.moveaxis(np.array(q["wall"]), 2, 0); th = 2 * np.pi * np.arange(p.W.shape[0]) / p.W.shape[0]
    p.W = np.stack([np.stack([r * np.cos(t), r * np.sin(t), z], -1) for t in th]); p._regrid()          # a round pot with the ring model's wall, on MuJoCo's own grid
    a = D.section(p); ok = bool(p.trace(np.array(q["aim_r"]), q["aim_h"], gap=q["gap"], low=q["low"])); b = D.section(p); fine = np.isfinite(b).all()
    return dict({k: v for k, v in q.items() if k != "wall"}, before=np.round(a, 6).tolist(), after=np.round(b, 6).tolist() if fine else None, ok=ok, fmax=round(float(p.fmax), 1),
                wobble=float(p.wobble()) if fine else None, sim_s=round(p.sim_s, 3), cpu_s=round(p.wall_s, 1))


if __name__ == "__main__":
    mode, n, *more = sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:])
    if mode == "pick":
        pick(n, *(more + [15, 3][len(more):]))
    else:
        todo = json.loads((OUT.parent / f"06_ring_visit_{n}.json").read_text()); done = {json.loads(s)["job"] for s in OUT.read_text().splitlines()} if OUT.exists() else set(); os.chdir(ROOT / "data/outputs"); t = time.time()
        with ProcessPoolExecutor(more[0] if more else 4, max_tasks_per_child=8) as ex:
            for f in as_completed([ex.submit(job, q) for q in todo if q["job"] not in done]):
                r = f.result()
                with OUT.open("a") as o:
                    o.write(json.dumps(r) + "\n")
                print(f"{time.time() - t:.0f}s", r["job"], r["shape"], r["kg"], "step", r["step"], "held" if r["ok"] else "collapsed", r["cpu_s"], flush=True)
