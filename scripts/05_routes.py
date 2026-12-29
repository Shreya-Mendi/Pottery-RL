"""Step 5: the step 3 script (03b_real_clay.py, same settings) follows all four routes of src/wheel/routes.py on the same throws. No learning.
Rules, throws and what counts as a difference: PLAN.md log, step 5, fixed before the first run.

Every route gets as many moves as the potter made and up to 60 pulls a move. Route a aims every move at the final shape and stops once it is there, so only the in-between targets differ.
"ring" runs the same throws, or with "all" every training throw, in the ring model as a preview (data/outputs/05_ring_preview.jsonl). It does not count: that model is a poor judge of collapses.
"run" makes the 48 throws x 4 routes in MuJoCo, one line each in data/outputs/05_routes.jsonl. Every pull is saved (05_state/), so stop and start freely; the first 24 throws hold one small and one large pot of every potter.
Usage: python scripts/05_routes.py ring|run [processes] [all]      python scripts/05_routes.py show [ring]
       python scripts/05_routes.py one <throw id> <route>    one run to look at, not written to the results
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
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.clay_profile import bench  # noqa: E402
from src.wheel import routes as R  # noqa: E402
from src.wheel.pot import Pot  # noqa: E402
from src.wheel.ring_pot import RingPot  # noqa: E402

B = importlib.import_module("03b_real_clay"); DATA = ROOT / "data/outputs"; OUT, RING, SAVE = DATA / "05_routes.jsonl", DATA / "05_ring_preview.jsonl", DATA / "05_state"
SEED, YS, NEAR = 5, 18e3, .15          # NEAR: cm, the script's own "there" (tol in Pot.pull)
FORMS = ("bowl", "cylinder", "sphere", "vase")
OLD = [5, 31, 37, 38, 54, 109, 120, 134, 138, 144, 164, 208, 224, 239, 251, 286, 314, 317, 326, 342, 350, 373, 419, 433, 449, 451, 456, 521, 527, 536, 552, 558, 561, 632, 666, 675, 684, 723, 742, 755,
       765, 785, 806, 827]             # throws the script was already run on from start to end, or looked at, before 27 Dec; never used here


class Saved(Pot):
    """Pot that writes down every pull, and on a restart reads the ones already made instead of making them again."""
    file, book = None, None

    def trace(self, r, h, speed=.030, gap=1.0, shift=0.0, low=None):
        n = self.count = getattr(self, "count", -1) + 1
        if n == len(self.book):
            self.fmax = 0.0; ok = bool(super().trace(r, h, speed, gap, shift, low)); a, b = self.outline(); fine = np.isfinite(b)
            line = dict(goal=self.goal, aim_h=round(100 * float(h), 2), low=low is not None, ok=ok, h=round(100 * b, 2) if fine else None, wobble=round(1000 * self.wobble(), 2) if fine else None, fmax=round(float(self.fmax), 1))
            self.book.append((line, {k: getattr(self, k) for k in B.STATE})); tmp = self.file.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(self.book)); tmp.replace(self.file)
        line, state = self.book[n]; vars(self).update(pickle.loads(pickle.dumps(state))); self.lines = [x for x, _ in self.book[:n + 1]]; return line["ok"]


def data():
    return bench.load("train").sort_values(["throw_id", "step"])


def targets(i, g):
    """The four routes of throw i, kept in SAVE because route c takes up to a minute to plan."""
    f = SAVE / f"routes_{i}.pkl"
    if not f.exists():
        x = R.routes(g); x["a"] = x["a"] * len(x["d"]); tmp = f.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(x)); tmp.replace(f)
    return pickle.loads(f.read_bytes())


def ready(i):
    d = data(); targets(i, d[d.throw_id == i])


def play(i, route, ring):
    d = data(); g = d[d.throw_id == i]; q = g.iloc[0]; way = targets(i, g)[route]; goal = way[-1]; Saved.file = SAVE / f"{i}_{route}.pkl"; Saved.book = pickle.loads(Saved.file.read_bytes()) if Saved.file.exists() else []
    B.Pot = RingPot if ring else Saved; p = B.pot(q.r_cm, q.height_cm, q["shape"], q.clay_kg, YS, True); log, ok = [], True
    for k, (r, h) in enumerate(way):
        if route == "a" and k and B.err(p, *goal) < NEAR:
            break
        p.goal = k + 1; ok, n = p.pull(np.asarray(r) / 100, h / 100, B.PASSES, gap=B.GAP, **B.PULL); s = p.outline()[1]
        log.append(dict(move=k + 1, ok=bool(ok), pulls=n, h_to=round(float(h), 1), h_got=round(100 * s, 1), err=B.err(p, r, h)))
        if not ok:
            break
    s = B.state(p); pulls = [] if ring else p.lines
    return dict(throw_id=int(i), route=route, potter=q.potter, community=q.community, shape=q["shape"], kg=float(q.clay_kg), ok=bool(ok), moves_done=len(log) - (not ok), moves=len(way), pulls=sum(x["pulls"] for x in log), h_from=round(float(q.height_cm), 1),
                h_to=round(float(goal[1]), 1), h_got=s["h_got"], err_after=B.err(p, *goal), r_got=s["r_got"], cpu_s=s["cpu_s"], log=log, **(dict(risk=round(p.risk, 2)) if ring else dict(fmax=max(x["fmax"] for x in pulls), wobble_max=max(x["wobble"] or 0 for x in pulls), each=pulls)))


def plan():
    """48 throws the script has never been run on: every potter gives one of each form, two small and two large; each of the 8 kinds comes 6 times. The first 24 hold one small and one large pot of every potter, and each form 6 times."""
    g = data().groupby("throw_id").first(); g = g[~g.index.isin(OLD)]; rng = np.random.default_rng(SEED); who = rng.permutation(sorted(g.potter.unique())); half = [[], []]
    for a, p in enumerate(who):
        for b, s in enumerate(FORMS):
            kg = (.75, 2.25)[(a + b + a // 4) % 2]; c = np.sort(g[(g.potter == p) & (g["shape"] == s) & (g.clay_kg == kg)].index); half[(b // 2 + a) % 2].append(int(rng.choice(c)))
    return half[0] + half[1]



def read(f):
    return pd.DataFrame(map(json.loads, f.read_text().splitlines()))


def boot(x, who, n=10000):
    """Mean over potters of each potter's mean, with a 95% bootstrap interval over potters."""
    m = pd.Series(np.asarray(x, float)).groupby(np.asarray(who)).mean().dropna().to_numpy(); s = m[np.random.default_rng(0).integers(0, len(m), (n, len(m)))].mean(1); return m.mean(), *np.percentile(s, [2.5, 97.5]), len(m)


def show(f):
    d = read(f); full = d.groupby("throw_id").route.nunique(); d = d[d.throw_id.isin(full.index[full == 4])].copy(); t = pd.read_csv(DATA / "04_tolerance.csv").rename(columns=dict(clay_kg="kg")); d = d.merge(t[["potter", "shape", "kg", "tolerance_cm"]], how="left")
    assert d.tolerance_cm.notna().all(); d["fell"] = ~d.ok; d["good"] = d.ok & (d.err_after <= d.tolerance_cm); d["h"] = d.h_got / d.h_to; d["tall"] = d.good & ((d.h - 1).abs() <= .1); d["mid"] = d.ok & (d.err_after <= .36)
    print(f"{d.throw_id.nunique()} throws with all four routes, {d.potter.nunique()} potters\nroute  collapse  error cm (held, median)  height (held)  success  and height within 10%  inside .36 cm  pulls  hours each")
    for r, x in d.groupby("route"):
        k = x[x.ok]; print(f"  {r}    {x.fell.mean():6.0%}   {k.err_after.median():10.3f}             {k.h.median():8.2f}       {x.good.mean():6.0%} {x.tall.mean():12.0%} {x.mid.mean():18.0%} {x.pulls.mean():11.0f} {x.cpu_s.mean() / 3600:8.2f}")
    w = d.set_index(["throw_id", "route"]).unstack("route"); who = w["potter"]["d"]
    for name, col in (("success", "good"), ("success and height", "tall"), ("collapse", "fell")):
        for o in "bca":
            m, lo, hi, n = boot(w[col]["d"].astype(float) - w[col][o].astype(float), who); print(f"{name}: potter's steps minus {o}: {100 * m:+.0f} points ({100 * lo:+.0f} to {100 * hi:+.0f}), {n} potters" + ("  <- interval leaves out 0" if lo > 0 or hi < 0 else ""))
    for o in "bca":
        k = (w["ok"]["d"] & w["ok"][o]).astype(bool)
        if k.any():
            m, lo, hi, n = boot((w["err_after"]["d"] - w["err_after"][o])[k], who[k]); print(f"error where both held: potter's steps minus {o}: {m:+.3f} cm ({lo:+.3f} to {hi:+.3f}), {k.sum()} throws, {n} potters")
    print(d.pivot_table(index=["shape", "kg"], columns="route", values=["fell", "good"], aggfunc="mean").round(2).to_string())


if __name__ == "__main__":
    mode = sys.argv[1]; SAVE.mkdir(exist_ok=True); os.chdir(DATA); t = time.time()
    if mode == "show":
        sys.exit(show(RING if "ring" in sys.argv else OUT))
    if mode == "one":
        r = play(int(sys.argv[2]), sys.argv[3], False); print({k: v for k, v in r.items() if k not in ("each", "r_got")}); sys.exit()
    ring = mode == "ring"; out = RING if ring else OUT; ids = plan(); ids += [int(i) for i in data().throw_id.unique() if i not in ids] if ring and "all" in sys.argv else []; done = {(r["throw_id"], r["route"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = [(i, r) for i in ids for r in "dbca" if (i, r) not in done]
    with ProcessPoolExecutor(int(sys.argv[2]) if sys.argv[2:] else 4, max_tasks_per_child=None if ring else 1) as ex:
        list(ex.map(ready, ids))
        for f in as_completed([ex.submit(play, *j, ring) for j in jobs]):
            r = f.result()
            with out.open("a") as o:
                o.write(json.dumps(r) + "\n")
            print(f"{time.time() - t:.0f}s", r["throw_id"], r["route"], r["shape"], r["kg"], "held" if r["ok"] else f"fell in move {r['moves_done'] + 1} of {r['moves']}", r["err_after"], f"{r['h_got']} of {r['h_to']}", r["pulls"], "pulls", flush=True)
