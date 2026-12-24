"""Can the simulated fingers do what the potters did, at real pot sizes?

moves:  40 random single moves from training potters, each started from the potter's own outline, on firm and soft clay.
throws: one whole throw per shape and clay weight, each move continuing from the simulated pot.
Writes data/outputs/03_real_pots.json as results arrive. About 70 minutes on 8 processes; pass moves or throws for one part.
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
from src.wheel.pot import Pot, outline_error  # noqa: E402
from src.wheel.scene import Clay  # noqa: E402

FIRM, SOFT, SEED, N = 20e3, 10e3, 0, 40


def pot(r, h, kg, ys):
    return Pot(np.asarray(r) / 100, h / 100, kg, Clay(yield_stress=ys, poisson=.4), n_theta=24, cell=.012, force=200)


def err(p, r, h):
    a, b = p.outline(); return round(outline_error(a * 100, b * 100, r, h), 3)


def cost(p):
    return dict(wobble=round(100 * p.wobble(), 2), fmax=round(float(p.fmax)), sim_s=round(p.sim_s, 1), cpu_s=round(p.wall_s, 1))


def move(i, ys):
    q = bench.moves(bench.load("train")).iloc[i]; p = pot(q.r_cm_from, q.height_cm_from, q.clay_kg, ys)
    e0 = err(p, q.r_cm_to, q.height_cm_to); ok, n = p.reshape(q.r_cm_to / 100, q.height_cm_to / 100)
    return dict(kind="move", row=int(i), yield_pa=ys, shape=q["shape"], kg=q.clay_kg, step=int(q.step), ok=ok, passes=n,
                h_from=round(q.height_cm_from, 1), h_to=round(q.height_cm_to, 1), h_got=round(100 * p.outline()[1], 1),
                err_before=e0, err_after=err(p, q.r_cm_to, q.height_cm_to), **cost(p))


def throw(shape, kg, ys):
    d = bench.load("train"); d = d[(d["shape"] == shape) & (d.clay_kg == kg)]
    c = d.groupby("throw_id").n_steps.first().sort_values(kind="stable"); g = d[d.throw_id == c.index[len(c) // 2]]
    q = g.iloc[0]; p = pot(q.r_cm, q.height_cm, kg, ys); e0 = err(p, g.iloc[-1].r_cm, g.iloc[-1].height_cm); log, ok = [], True
    for _, q in g.iloc[1:].iterrows():
        ok, n = p.reshape(q.r_cm / 100, q.height_cm / 100)
        log.append(dict(step=int(q.step), ok=ok, passes=n, h_to=round(q.height_cm, 1), h_got=round(100 * p.outline()[1], 1), err=err(p, q.r_cm, q.height_cm)))
        if not ok:
            break
    last = g.iloc[-1]
    return dict(kind="throw", throw_id=int(last.throw_id), yield_pa=ys, shape=shape, kg=kg, ok=ok, moves_done=len(log) - (not ok), moves=len(g) - 1,
                h_from=round(g.iloc[0].height_cm, 1), h_to=round(last.height_cm, 1), h_got=round(100 * p.outline()[1], 1), err_before=e0,
                err_after=err(p, last.r_cm, last.height_cm), log=log, **cost(p))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.chdir(ROOT / "data/outputs"); out = Path("03_real_pots.json"); res = []
    n = len(bench.moves(bench.load("train"))); rows = np.random.default_rng(SEED).choice(n, N, replace=False)
    with ProcessPoolExecutor(8) as ex:
        f = []
        if part in ("all", "throws"):
            f += [ex.submit(throw, s, k, FIRM) for k in (2.25, .75) for s in ("cylinder", "bowl", "sphere", "vase")]
        if part in ("all", "moves"):
            f += [ex.submit(move, i, y) for y in (FIRM, SOFT) for i in rows]
        t = time.time()
        for x in as_completed(f):
            r = x.result(); res.append(r); out.write_text(json.dumps(res, indent=1))
            print(f"{time.time() - t:.0f}s", {k: v for k, v in r.items() if k != "log"}, flush=True)
