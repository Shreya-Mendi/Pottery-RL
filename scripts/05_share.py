"""Step 5 on a second machine: the same runs as 05_routes.py, starting from the last of the 48 throws and working back, so two machines meet in the middle.
A throw is only used if one machine made all four of its routes, so the comparison between routes never mixes machines.

First the small bowl (throw 252) is made on all four routes and compared with the first machine's numbers. It stops there unless held or fell, height and pulls are the same and the error is within .005 cm
(MuJoCo repeats a pull only to about .001 cm, so two kinds of processor need not agree to the last digit).
Then two hard throws the first machine has finished (511 and 213: 4 falls, 4 held) are made again, only to see how often the two machines disagree. The first machine's runs of them are the ones that count.
Results: data/outputs/05_routes_share.jsonl. Every pull is saved in 05_state/, so stop and start freely with the same command.
Usage: python scripts/05_share.py [processes]
"""
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
M = importlib.import_module("05_routes"); OUT = M.DATA / "05_routes_share.jsonl"
FIRST, WANT = 252, dict(d=(True, .325, 5.7, 12), b=(True, .358, 5.7, 12), a=(True, .251, 5.9, 18), c=(True, .265, 5.9, 17))      # held, error cm, height cm, pulls
NEAR, HARD = .005, [511, 213]


def rows():
    return [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []


def make(ids, n, t):
    done = {(r["throw_id"], r["route"]) for r in rows()}; jobs = [(i, r) for i in ids for r in "dbca" if (i, r) not in done]
    with ProcessPoolExecutor(n, max_tasks_per_child=1) as ex:
        list(ex.map(M.ready, ids))
        for f in as_completed([ex.submit(M.play, *j, False) for j in jobs]):
            r = f.result()
            with OUT.open("a") as o:
                o.write(json.dumps(r) + "\n")
            print(f"{time.time() - t:.0f}s", r["throw_id"], r["route"], r["shape"], r["kg"], "held" if r["ok"] else f"fell in move {r['moves_done'] + 1} of {r['moves']}", r["err_after"], f"{r['h_got']} of {r['h_to']}", r["pulls"], "pulls", flush=True)


if __name__ == "__main__":
    n = int(sys.argv[1]) if sys.argv[1:] else max(1, os.cpu_count() // 2); M.SAVE.mkdir(exist_ok=True); os.chdir(M.DATA); t = time.time(); make([FIRST], n, t)
    got = {r["route"]: (r["ok"], r["err_after"], r["h_got"], r["pulls"]) for r in rows() if r["throw_id"] == FIRST}; same = all(r in got and got[r][::2] == WANT[r][::2] and got[r][3] == WANT[r][3] and abs(got[r][1] - WANT[r][1]) <= NEAR for r in WANT); print("check on throw 252:", f"the same as the first machine to {NEAR} cm" if same else f"DIFFERENT, stopping. Here {got}, first machine {WANT}", flush=True)
    if not same:
        sys.exit(1)
    make(HARD, n, t); make(M.plan()[::-1][:24], n, t); print("all 24 throws are done")
