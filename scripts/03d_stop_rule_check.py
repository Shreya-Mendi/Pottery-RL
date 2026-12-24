"""Does the scripted pull reach the potters' shapes once height gained counts as progress (Pot.pull, climb)?

Early: the first two moves, played one after the other, of the four 0.75 kg throws in 03b_real_clay.py. Late: the six single moves of
03c_finger_check.py. 18 kPa, normal fingers, slowing wheel, pinch 0.9, no tightening, at most 60 pulls a move.
Pass mark set before running: no collapse in any of the ten; each early case ends within 0.2 cm of the potter's outline; no late move ends
more than 0.03 cm worse than in 03c. 
Result: 7 of 10 (data/outputs/03d_stop_rule.jsonl). "big" reruns the ten with steps of up to 16 mm / 0.6 a pull (was 4 mm / 0.15) and the outer
finger starting 4 mm above the wheel, into 03e_big_low.jsonl. Its pass mark adds, before running: no wall height thinner than half its target.
Result: 5 of 10, four collapses on thinner walls. "adapt" starts gentle and uses big steps or the low start only when the clay calls for them
(Pot.pull, adapt), into 03f_adapt.jsonl, with the same pass mark as "big". Result: 9 of 10, bowl 0.209 cm.
"foot" also lets the base narrow (Pot.narrow_foot), into 03g_foot.jsonl, same pass mark. Result: 10 of 10. Appends and skips finished cases.
Usage: python scripts/03d_stop_rule_check.py [processes] [big|adapt|foot]
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.clay_profile import bench  # noqa: E402
from src.wheel import stress as S  # noqa: E402
from src.wheel.pot import Pot, outline_error  # noqa: E402
from src.wheel.scene import Clay  # noqa: E402

MODE = next((m for m in ("big", "adapt", "foot") if m in sys.argv), None)
OUT = ROOT / "data/outputs" / {"big": "03e_big_low.jsonl", "adapt": "03f_adapt.jsonl", "foot": "03g_foot.jsonl", None: "03d_stop_rule.jsonl"}[MODE]
STEP = {"big": dict(dr=.016, thin=.6, low=.004), "adapt": dict(low=.004, adapt=True), "foot": dict(low=.004, adapt=True, foot=True), None: {}}[MODE]
CASES = ("sphere", 2008, 3025, 295, "bowl", "vase", "cylinder", 318, 2145, 2209)


def go(case):
    d = bench.load("train")
    if isinstance(case, int):
        q = bench.moves(d).iloc[case]; shape, kg = q["shape"], float(q.clay_kg); o = [(q.r_cm_from, q.height_cm_from), (q.r_cm_to, q.height_cm_to)]
    else:
        shape, kg = case, .75; x = d[(d["shape"] == shape) & (d.clay_kg == kg)]
        c = x.groupby("throw_id").n_steps.first().sort_values(kind="stable"); g = x[x.throw_id == c.index[len(c) // 2]]; o = list(zip(g.r_cm, g.height_cm))[:3]
    w = S.WALL[shape, kg]
    p = Pot(o[0][0] / 100, o[0][1] / 100, kg, Clay(yield_stress=18e3, young=S.YOUNG, poisson=S.POISSON, density=S.RHO), n_theta=24, cell=.012, force=200,
            kp=2e4, slow_from=.06, floor=w[0] / 1e3, profile=np.array(w[1:]) / 1e3)
    log = []
    for r, h in o[1:]:
        ok, n = p.pull(r / 100, h / 100, **STEP); zz, now = p.wall_now(); a, b = p.outline()
        log.append(dict(ok=ok, pulls=n, h_got=round(100 * b, 2), h_to=round(float(h), 2), err_cm=round(outline_error(100 * a, 100 * b, r, h), 3),
                        thinnest=round(float((now / p.wall(np.asarray(r) / 100, h / 100, zz * h / 100 / zz[-1])).min()), 2)))
        if not ok:
            break
    return dict(case=case, shape=shape, kg=kg, ok=ok, err_cm=log[-1]["err_cm"], wobble_mm=round(1e3 * p.wobble(), 1), fmax_n=round(float(p.fmax)),
                sim_s=round(p.sim_s, 1), cpu_s=round(p.wall_s), moves=log)


if __name__ == "__main__":
    done = {json.loads(l)["case"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    os.chdir(ROOT / "data/outputs"); t = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        for f in as_completed([ex.submit(go, c) for c in CASES if c not in done]):
            r = f.result()
            with OUT.open("a") as o:
                o.write(json.dumps(r) + "\n")
            print(f"{time.time() - t:.0f}s", json.dumps(r), flush=True)
