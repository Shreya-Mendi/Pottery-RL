"""Step 1 go/no-go: does clay on a spinning wheel behave, and is it fast enough to train on?

Runs independent trials in parallel (about a minute) and writes data/outputs/01_physics_check.json.
Usage: python scripts/01_physics_check.py [name-filter]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.wheel import trials  # noqa: E402
from src.wheel.scene import Clay  # noqa: E402

FIRM = dict(yield_stress=20e3)
SOFT = dict(yield_stress=10e3)
G3 = [.013, .011, .009]
J = {
    "spin/100rpm": ("spin", SOFT, 100, {}),
    "spin/250rpm": ("spin", SOFT, 250, {}),
    "spin/100rpm_2kPa": ("spin", dict(yield_stress=2e3), 100, {}),
    "press/5mm_elastic_control": ("press", dict(yield_stress=0), .005, {}),
    "press/5mm_soft": ("press", SOFT, .005, {}),
    "press/5mm_firm": ("press", FIRM, .005, {}),
    "press/5mm_yieldstrain3pct": ("press", dict(young=3.3e5), .005, {}),
    "press/5mm_yieldstrain10pct": ("press", dict(young=1e5), .005, {}),
    "press/8mm_soft": ("press", SOFT, .008, {}),
    "press/8mm_soft_supported": ("press", SOFT, .008, dict(support=True)),
    "press/8mm_firm_supported": ("press", FIRM, .008, dict(support=True)),
    "belly/20mm_soft": ("belly", SOFT, .020, {}),
    "belly/20mm_firm": ("belly", FIRM, .020, {}),
    "speed/base": ("pull", FIRM, G3, {}),
    "speed/tol1e-5": ("pull", FIRM, G3, dict(tolerance=1e-5)),
    "speed/dt4ms": ("pull", FIRM, G3, dict(dt=.004)),
    "speed/theta16": ("pull", dict(n_theta=16, **FIRM), G3, {}),
    "speed/theta16_dt4ms_tol1e-5": ("pull", dict(n_theta=16, **FIRM), G3, dict(dt=.004, tolerance=1e-5)),
    "speed/finer_theta32_nz9": ("pull", dict(n_theta=32, n_z=9, **FIRM), G3, {}),
}


def run(k):
    fn, clay, arg, kw = J[k]
    return dict(clay=clay, arg=arg, options=kw, **getattr(trials, fn)(Clay(**clay), arg, **kw))


if __name__ == "__main__":
    os.chdir(ROOT / "data/outputs")  # MuJoCo drops its warning log in the working directory
    out = Path("01_physics_check.json")
    keep = json.loads(out.read_text()) if out.exists() else {}
    names = [k for k in J if len(sys.argv) < 2 or sys.argv[1] in k]
    with ProcessPoolExecutor(8) as ex:
        futs = {ex.submit(run, k): k for k in names}
        for f in as_completed(futs):
            keep[futs[f]] = f.result()
    out.write_text(json.dumps({k: keep[k] for k in J if k in keep}, indent=1))
    for k in names:
        r = keep[k]
        show = [f"{x}={r[x]}" for x in ("ok", "max_dr", "pressed", "after", "kept", "asked", "widened", "best_height",
                                        "height", "wobble", "volume", "J_min", "fmax", "steps_per_s", "realtime", "warnings") if x in r]
        print(k, *show)
        for p in r.get("passes", []):
            print("    gap", p["gap"], p["ok"], "H", p["height"], "wall", p["wall"], "wob", p["wobble"], "J", p["J_min"])
