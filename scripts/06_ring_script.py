"""Whole MuJoCo throws by the step 3 script (03b_real_clay.py: same start, targets and settings), with every pull written down, for the ring model.

The first data came from random pulls and from shapes the ring model gets to; this adds the shapes MuJoCo itself gets to when the script throws.
Fitting potters only, and none of the seven step 3 throws. Three throws of each of the 8 kinds of pot, up to 60 pulls each. One line per pull in data/outputs/06_ring_script.jsonl,
same format as 06_ring_data.jsonl. Every pull is saved, so stop and start freely.
Usage: python scripts/06_ring_script.py run [processes] [throws per kind]
       python scripts/06_ring_script.py look <throw id>     one throw to look at, for example a step 3 throw: pulls stay in data/outputs/06_script_state and are never fitted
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
from src.wheel.pot import Pot  # noqa: E402

B, D = importlib.import_module("03b_real_clay"), importlib.import_module("06_ring_data"); OUT, SAVE = ROOT / "data/outputs/06_ring_script.jsonl", ROOT / "data/outputs/06_script_state"; PULLS = 60


class Enough(Exception):
    pass


class Written(Pot):
    """Pot that writes down every pull (the wall before and after, what was asked), and on a restart reads the ones already made instead of making them again."""
    file, book = None, None

    def trace(self, r, h, speed=.030, gap=1.0, shift=0.0, low=None):
        n = self.count = getattr(self, "count", -1) + 1
        if n == PULLS:
            raise Enough
        if n == len(self.book):
            a, self.fmax, t, s = D.section(self), 0.0, self.wall_s, self.sim_s; ok = bool(super().trace(r, h, speed, gap, shift, low)); b = D.section(self); fine = np.isfinite(b).all()
            line = dict(pull=n, step=self.goal, gap=gap, low=low, aim_r=np.round(r, 6).tolist(), aim_h=float(h), before=np.round(a, 6).tolist(), after=np.round(b, 6).tolist() if fine else None, ok=ok,
                        fmax=round(float(self.fmax), 1), wobble=float(self.wobble()) if fine else None, sim_s=round(self.sim_s - s, 3), cpu_s=round(self.wall_s - t, 1))
            self.book.append((line, {k: getattr(self, k) for k in B.STATE})); tmp = self.file.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(self.book)); tmp.replace(self.file)
        vars(self).update(pickle.loads(pickle.dumps(self.book[n][1]))); return self.book[n][0]["ok"]


def job(i):
    d = bench.load("train"); g = d[d.throw_id == i].sort_values("step"); q = g.iloc[0]; Written.file = SAVE / f"{i}.pkl"; Written.book = pickle.loads(Written.file.read_bytes()) if Written.file.exists() else []
    p = D.new_pot(q.r_cm / 100, q.height_cm / 100, q["shape"], q.clay_kg, cls=Written)
    try:
        for t in g.iloc[1:].itertuples():
            p.goal = int(t.step)
            if not p.pull(t.r_cm / 100, t.height_cm / 100, B.PASSES, gap=B.GAP, **B.PULL)[0]:
                break
    except Enough:
        pass
    return [dict(job=int(i), potter=q.potter, shape=q["shape"], kg=float(q.clay_kg), throw_id=int(i), script=True, **line) for line, _ in Written.book]


def plan(each):
    d = bench.load("train"); used = {r["throw_id"] for r in map(json.loads, B.OUT.read_text().splitlines()) if r["kind"] == "throw"} | {5}; d = d[~d.potter.isin(D.CHECK) & ~d.throw_id.isin(used)]; rng = np.random.default_rng(10)
    kinds = [(s, k) for k in (2.25, .75) for s in ("vase", "sphere", "bowl", "cylinder")]; ids = {q: rng.permutation(np.sort(d[(d["shape"] == q[0]) & (d.clay_kg == q[1])].throw_id.unique())) for q in kinds}
    return [int(ids[q][n]) for n in range(each) for q in kinds]


if __name__ == "__main__":
    mode, *more = sys.argv[1], *map(int, sys.argv[2:]); SAVE.mkdir(exist_ok=True); os.chdir(ROOT / "data/outputs"); t = time.time()
    if mode == "look":
        for r in job(more[0]):
            print(r["pull"], "step", r["step"], r["ok"], f"{100 * np.array(r['after'])[1, -1, 1]:.2f} cm tall", r["cpu_s"], flush=True)
    else:
        done = {json.loads(s)["job"] for s in OUT.read_text().splitlines()} if OUT.exists() else set()
        with ProcessPoolExecutor(more[0] if more else 4, max_tasks_per_child=1) as ex:
            for f in as_completed([ex.submit(job, i) for i in plan(more[1] if len(more) > 1 else 3) if i not in done]):
                rows = f.result()
                with OUT.open("a") as o:
                    o.writelines(json.dumps(r) + "\n" for r in rows)
                print(f"{time.time() - t:.0f}s", rows[0]["job"], rows[0]["shape"], rows[0]["kg"], len(rows), "pulls", "held" if rows[-1]["ok"] else "collapsed", flush=True)
