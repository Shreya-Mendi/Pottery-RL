"""Step 5 control, in MuJoCo: the first 24 throws of 05_routes.py on all four routes again, with a script that gives up later. Everything else is the same.
Why: in the ring model a third to a bit over half of the potter's steps' lead came from the script quitting early on the other routes (05_ring_controls.py). Rule fixed in the PLAN.md log before the first MuJoCo result.

Later: two pulls in a row under 0.1 mm of outline and 0.2 mm of height end a move, instead of 0.2 and 0.5. Until the old script first gives up, both make exactly the same pulls, so those are read from its saved ones (05_state/).
Results: data/outputs/05_patient.jsonl. Own pulls: 05_patient_state/. Run it after 05_routes.py is done; stop and start freely.
Usage: python scripts/05_patient.py run [processes]      python scripts/05_patient.py show      python scripts/05_patient.py one <throw id> <route>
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
M = importlib.import_module("05_routes"); B, MAIN, OUT = M.B, M.SAVE, M.DATA / "05_patient.jsonl"
LATER = dict(stall=1e-4, climb=2e-4); targets = M.targets


class Patient(M.Saved):
    """Saved that first takes over the old script's pulls, for as long as the two have made the same ones."""
    def trace(self, r, h, *a, **k):
        n = getattr(self, "count", -1) + 1
        if n == 0:
            f = MAIN / self.file.name; self.old = M.pickle.loads(f.read_bytes()) if f.exists() else []; self.taken = 0
        if n == len(self.book) and n < len(self.old) and all(x[0] == y[0] for x, y in zip(self.book, self.old)):
            x = self.old[n][0]
            if x["goal"] == self.goal and x["aim_h"] == round(100 * float(h), 2):
                self.book.append(self.old[n]); self.taken += 1
        return super().trace(r, h, *a, **k)


def play(i, route):
    M.SAVE, M.Saved, B.PULL = ROOT / "data/outputs/05_patient_state", Patient, dict(B.PULL, **LATER)
    M.targets = lambda i, g: M.pickle.loads((MAIN / f"routes_{i}.pkl").read_bytes())      # the routes the old script was given
    return M.play(i, route, False)


if __name__ == "__main__":
    mode = sys.argv[1]; (M.DATA / "05_patient_state").mkdir(exist_ok=True); os.chdir(M.DATA); t = time.time(); ids = M.plan()[:24]
    if mode == "show":
        read = M.read; M.read = lambda f: read(f)[lambda d: d.throw_id.isin(ids)]
        print("the script as it was, first 24 throws"); M.show(M.OUT); print("\nthe script that gives up later, first 24 throws"); sys.exit(M.show(OUT))
    if mode == "one":
        r = play(int(sys.argv[2]), sys.argv[3]); print({k: v for k, v in r.items() if k not in ("each", "r_got")}); sys.exit()
    done = {(r["throw_id"], r["route"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set(); jobs = [(i, r) for i in ids for r in "dbca" if (i, r) not in done]
    with ProcessPoolExecutor(int(sys.argv[2]) if sys.argv[2:] else 4, max_tasks_per_child=1) as ex:
        for f in as_completed([ex.submit(play, *j) for j in jobs]):
            r = f.result()
            with OUT.open("a") as o:
                o.write(json.dumps(r) + "\n")
            print(f"{time.time() - t:.0f}s", r["throw_id"], r["route"], r["shape"], r["kg"], "held" if r["ok"] else f"fell in move {r['moves_done'] + 1} of {r['moves']}", r["err_after"], f"{r['h_got']} of {r['h_to']}", r["pulls"], "pulls", flush=True)
