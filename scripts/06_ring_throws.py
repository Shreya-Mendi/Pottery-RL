"""Does the ring model still match MuJoCo over many pulls? It is driven by the step 3 script (03b_real_clay.py: same starts, targets, settings) and compared
with the MuJoCo runs in data/outputs/03b_real_clay.jsonl. Pass mark: PLAN.md log, step 6, fixed before the first run. Takes a minute or two.

Usage: python scripts/06_ring_throws.py          prints one line per run and the marks, writes data/outputs/06_ring_throws.json (development since 25 Dec: the model was changed after this test)
       python scripts/06_ring_throws.py judge    the same on the new runs of scripts/06_ring_judge.py, writes data/outputs/06_ring_judge.json. Once, and only when all 48 runs are in
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.clay_profile import bench  # noqa: E402
from src.wheel.pot import outline_error  # noqa: E402
from src.wheel.ring_pot import RingPot  # noqa: E402

B = importlib.import_module("03b_real_clay"); B.Pot = RingPot


def drive(p, targets):
    """The scripted moves to each target in turn, stopping at a collapse. Returns moves finished, held, pulls, and the highest collapse score."""
    top, pulls = [-99.0], 0; trace = p.trace
    def watched(*a, **k):
        r = trace(*a, **k); top[0] = max(top[0], p.risk); return r
    p.trace = watched
    for i, (r, h) in enumerate(targets):
        ok, n = p.pull(np.asarray(r) / 100, h / 100, B.PASSES, gap=B.GAP, **B.PULL); pulls += n
        if not ok:
            return i, False, pulls, top[0]
    return len(targets), True, pulls, top[0]


def compare(q, d, moves):
    if q["kind"] == "move":
        m = moves.iloc[q["key"]]; start, targets, held = (m.r_cm_from, m.height_cm_from), [(m.r_cm_to, m.height_cm_to)], q["passes"]
    else:
        g = d[d.throw_id == q["throw_id"]].sort_values("step"); s = [(x.r_cm, x.height_cm) for x in g.itertuples()]; start, targets, held = s[0], s[1:], sum(x["passes"] for x in q["log"])
    p = B.pot(*start, q["shape"], q["kg"], q["yield_pa"], q["slow"]); n, ok, pulls, top = drive(p, targets); r, h = p.outline(); goal = targets[-1]; e = lambda a, b: outline_error(*a, *b)
    real, mine = (np.array(q["r_got"]), q["h_got"]), (100 * r, 100 * h)
    return dict(kind=q["kind"], key=q["key"], shape=q["shape"], kg=q["kg"], held_mujoco=q["ok"], held_ring=ok, moves=len(targets), moves_ring=n, pulls_mujoco=held, pulls_ring=pulls, top_score=round(top, 2),
                difference=round(e(real, mine), 3), target_off_mujoco=round(e(real, goal), 3), target_off_ring=round(e(mine, goal), 3), height_mujoco=q["h_got"], height_ring=round(100 * h, 1), height_target=round(goal[1], 1))


if __name__ == "__main__":
    judge = sys.argv[1:] == ["judge"]; runs, out = (ROOT / "data/outputs/06_ring_judge.jsonl", ROOT / "data/outputs/06_ring_judge.json") if judge else (B.OUT, ROOT / "data/outputs/06_ring_throws.json"); runs = [json.loads(s) for s in runs.read_text().splitlines()] if runs.exists() else []
    if judge and (out.exists() or len(runs) != 48):
        sys.exit(f"already judged: {out}" if out.exists() else f"{len(runs)} of 48 runs are in")
    d = bench.load("train"); moves = bench.moves(d); R = [compare(q, d, moves) for q in runs]
    for r in R:
        if r["kind"] == "throw" or not r["held_ring"] or not r["held_mujoco"] or r["pulls_mujoco"] >= 5:
            print({k: v for k, v in r.items() if k not in ("moves", "kg")})
    H = [r for r in R if r["held_mujoco"]]; both = [r for r in H if r["held_ring"]]; med = lambda rows, k: float(np.median([r[k] for r in rows])) if rows else float("nan")
    M, T = [r for r in both if r["kind"] == "move"], [r for r in both if r["kind"] == "throw"]; long = [r for r in both if r["kind"] == "throw" or r["pulls_mujoco"] >= 5]
    s = dict(runs=len(R), held_mujoco=len(H), also_held=len(both) / len(H), moves=len(M), moves_difference=med(M, "difference"), throws=len(T), throws_difference=med(T, "difference"), long_runs=len(long), long_difference=med(long, "difference"),
             long_target_off=med(long, "target_off_mujoco"), collapses_mujoco=len(R) - len(H), collapses_caught=sum(not r["held_ring"] for r in R if not r["held_mujoco"]))
    s["pass"] = bool(s["also_held"] >= .9 and s["moves_difference"] <= .15 and s["throws_difference"] <= .18 and s["long_difference"] < s["long_target_off"])
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}, "PASS" if s["pass"] else "FAIL"); out.write_text(json.dumps(dict(summary=s, runs=R), indent=1))
