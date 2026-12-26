"""New MuJoCo runs that judge the fixed ring model: the step 3 script (03b_real_clay.py, same settings) on the three judging potters. What is run and the marks: PLAN.md log, step 6.

40 random moves, and for each of the 8 kinds of pot the throw with the median number of steps. Results go to data/outputs/06_ring_judge.jsonl; compare with
"python scripts/06_ring_throws.py judge", once. Every pull is saved, so stop and start freely.
"pulls": random pulls as in 06_ring_data.py, 80 jobs by the same three potters, for "06_ring_fit.py judge", in data/outputs/06_ring_judge_pulls.jsonl.
Usage: python scripts/06_ring_judge.py [processes]        the judging runs
       python scripts/06_ring_judge.py pulls [processes]  the single pulls
       python scripts/06_ring_judge.py step3 [processes]  not judging: the throws 03b_real_clay.py has not finished, with every pull saved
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

B, D = importlib.import_module("03b_real_clay"), importlib.import_module("06_ring_data"); OUT, SAVE = ROOT / "data/outputs/06_ring_judge.jsonl", ROOT / "data/outputs/06_judge_state"; SEED, MOVES, YS = 9, 40, 18e3; PULLS, JOBS, FIRST = OUT.with_name("06_ring_judge_pulls.jsonl"), 80, 1000


class SavedPot(Pot):
    """Pot that writes down every pull, and on a restart reads the ones already made instead of making them again."""
    file = None

    def trace(self, *a, **k):
        book = pickle.loads(self.file.read_bytes()) if self.file.exists() else {}; at = self.steps
        if at not in book:
            ok = super().trace(*a, **k); book[at] = ({s: getattr(self, s) for s in B.STATE}, ok); tmp = self.file.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(book)); tmp.replace(self.file)
        vars(self).update(pickle.loads(pickle.dumps(book[at][0]))); return book[at][1]


def plan():
    d = bench.load("train"); m = bench.moves(d); seen = {r["key"] for r in map(json.loads, B.OUT.read_text().splitlines()) if r["kind"] == "move"}; mine = [i for i in np.flatnonzero(m.potter.isin(D.CHECK)) if i not in seen]
    jobs = [("move", int(i)) for i in np.random.default_rng(SEED).choice(mine, MOVES, replace=False)]; d = d[d.potter.isin(D.CHECK)]
    for k in (.75, 2.25):
        for s in ("cylinder", "bowl", "sphere", "vase"):
            c = d[(d["shape"] == s) & (d.clay_kg == k)].groupby("throw_id").n_steps.first().sort_values(kind="stable"); jobs.append(("throw", int(c.index[len(c) // 2])))
    return jobs


def throw(i):
    d = bench.load("train"); g = d[d.throw_id == i].sort_values("step"); q, last = g.iloc[0], g.iloc[-1]; p = B.pot(q.r_cm, q.height_cm, q["shape"], q.clay_kg, YS, True); log, ok = [], True
    for t in g.iloc[1:].itertuples():
        ok, n = p.pull(t.r_cm / 100, t.height_cm / 100, B.PASSES, gap=B.GAP, **B.PULL); log.append(dict(step=int(t.step), ok=ok, passes=n, h_to=round(t.height_cm, 1), err=B.err(p, t.r_cm, t.height_cm), **B.state(p)))
        if not ok:
            break
    return dict(throw_id=i, potter=q.potter, shape=q["shape"], kg=float(q.clay_kg), ok=ok, moves_done=len(log) - (not ok), moves=len(g) - 1, h_to=round(last.height_cm, 1), err_after=B.err(p, last.r_cm, last.height_cm), log=log, **B.state(p))


def run(kind, key):
    B.Pot = SavedPot; SavedPot.file = SAVE / f"{kind}_{key}.pkl".replace(" ", "_")
    return B.run("throw", key, YS, True) if isinstance(key, str) else dict(kind=kind, key=key, yield_pa=YS, slow=True, **(B.move(key, YS, True) if kind == "move" else throw(key)))


def pulls(n):
    """The first JOBS jobs of 06_ring_data.py from FIRST on that draw a judging potter."""
    d = bench.load("train").sort_values(["throw_id", "step"]); js = [j for j in range(FIRST, FIRST + 2000) if D.draw(j, d)[1].potter in D.CHECK][:JOBS]; done = {json.loads(s)["job"] for s in PULLS.read_text().splitlines()} if PULLS.exists() else set(); t = time.time(); os.chdir(ROOT / "data/outputs")
    with ProcessPoolExecutor(n, max_tasks_per_child=4) as ex:
        for f in as_completed([ex.submit(D.job, j) for j in js if j not in done]):
            r = f.result(); PULLS.open("a").writelines(json.dumps(q) + "\n" for q in r); print(f"{time.time() - t:.0f}s", r[0]["job"], len(r), "pulls", flush=True)


if __name__ == "__main__":
    if "pulls" in sys.argv:
        sys.exit(pulls(int(sys.argv[2]) if sys.argv[2:] else 4))
    old = "step3" in sys.argv; n = [int(a) for a in sys.argv[1:] if a.isdigit()]; out = B.OUT if old else OUT; SAVE.mkdir(exist_ok=True); done = {(r["kind"], r["key"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = [("throw", f"{s} {k}") for k in (2.25, .75) for s in ("cylinder", "bowl", "sphere", "vase")] if old else plan()[::-1]; jobs = [j for j in jobs if j not in done]; os.chdir(ROOT / "data/outputs"); t = time.time()
    with ProcessPoolExecutor(n[0] if n else 4, max_tasks_per_child=1) as ex:
        for f in as_completed([ex.submit(run, *j) for j in jobs]):
            r = f.result()
            with out.open("a") as o:
                o.write(json.dumps(r) + "\n")
            print(f"{time.time() - t:.0f}s", r["kind"], r["key"], r["shape"], r["kg"], "done", r["cpu_s"], flush=True)
