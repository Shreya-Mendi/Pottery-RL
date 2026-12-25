"""Step 6: one real pull (training move 2145) in MuJoCo and in MuJoCo Warp. Same answer, and how fast with many pots at once?

Speed is timed while both fingers press hard on the clay, and compared with one CPU core of the same machine. Every pot in a batch does
the same pull, so its difference from MuJoCo is checked too. 100 solver iterations are not enough in single precision (the clay blew up
in 4.0.0), so both simulators get 300. Needs mujoco and mujoco-warp 4.2.0. Runs without a GPU, slowly.
Usage: python scripts/06_gpu_check.py [seconds of simulated time to compare] [pots,pots,...]
"""
import json
import sys
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

wp.config.quiet = True
T, WORLDS = float(sys.argv[1]) if len(sys.argv) > 1 else 99, [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else []
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.clay_profile import bench  # noqa: E402
from src.wheel import pot as P, stress as S  # noqa: E402
from src.wheel.scene import Clay  # noqa: E402

q = bench.moves(bench.load("train")).iloc[2145]; w = S.WALL[q["shape"], q.clay_kg]
p = P.Pot(np.asarray(q.r_cm_from) / 100, q.height_cm_from / 100, q.clay_kg, Clay(yield_stress=18e3, young=S.YOUNG, poisson=S.POISSON, density=S.RHO),
          n_theta=24, cell=.012, force=200, kp=2e4, floor=w[0] / 1000, profile=np.array(w[1:]) / 1000, slow_from=.06)
# record the model, controls and vertex positions of a normal MuJoCo pass
rec = dict(ctrl=[], x=[], nefc=0, ncon=0); step = mujoco.mj_step
MID, N = 1000, 200          # speed is timed over these steps, where both fingers press hard on the clay
def spy(m, d):
    if not rec["ctrl"]:
        rec.update(m=m, q0=d.qpos.copy(), v0=d.qvel.copy())
    if len(rec["ctrl"]) == MID:
        rec["mid"] = mujoco.MjData(m); mujoco.mj_copyData(rec["mid"], m, d); rec["t_mid"] = time.perf_counter()
    if len(rec["ctrl"]) == MID + N:
        rec["cpu_mid"] = N / (time.perf_counter() - rec["t_mid"])
    rec["ctrl"].append(d.ctrl.copy()); m.opt.iterations = 300; step(m, d); rec["x"].append(d.flexvert_xpos.copy().astype(np.float32)); rec["f"] = rec.get("f", []) + [d.actuator_force.copy()]
    rec["nefc"], rec["ncon"] = max(rec["nefc"], d.nefc), max(rec["ncon"], d.ncon)
mujoco.mj_step = spy; t = time.perf_counter(); ok = p.trace(np.asarray(q.r_cm_to) / 100, q.height_cm_to / 100, gap=.9); cpu = time.perf_counter() - t; mujoco.mj_step = step
m = rec["m"]; C = np.array(rec["ctrl"], np.float32); X = np.array(rec["x"]); F = np.array(rec["f"]); dt = m.opt.timestep
print(f"MuJoCo: finished={ok}, {len(C)} steps in {cpu:.1f} s ({len(C) / cpu:.0f} steps/s), {m.nv} dof, max constraints {rec['nefc']}, max contacts {rec['ncon']}", flush=True)
print("Warp devices:", [str(d) for d in wp.get_devices()], flush=True)

NCON, NJ = 256, 256          # room per pot; this pull needs about 12 contacts and 48 constraints


def make(n, mid=False):
    if mid:
        d = rec["mid"]
    else:
        d = mujoco.MjData(m); d.qpos[:], d.qvel[:], d.ctrl[:] = rec["q0"], rec["v0"], C[0]; mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    return mw, mjw.put_data(m, d, nworld=n, nconmax=NCON, njmax=NJ)

def stepper(mw, dw):
    if not wp.get_device().is_cuda:
        return lambda: mjw.step(mw, dw)
    with wp.ScopedCapture() as c:          # records the step without running it
        mjw.step(mw, dw)
    return lambda: wp.capture_launch(c.graph)

n = min(len(C), int(T / dt)); mw, dw = make(1); go = stepper(mw, dw); worst = 0; t = time.perf_counter()
for i in range(n):
    dw.ctrl.assign(C[i:i + 1]); go()
    if i % 100 == 99 or i == n - 1:
        x = dw.flexvert_xpos.numpy()[0]; e = 1e3 * np.linalg.norm(x - X[i], axis=1); worst = max(worst, float(np.nan_to_num(e, nan=1e9).max()))
        print(f"t={(i + 1) * dt:.2f}s  difference mean {e.mean():.3f} mm, max {e.max():.3f} mm | finger force MuJoCo {np.round(F[i][1:], 1)} Warp {np.round(dw.actuator_force.numpy()[0][1:], 1)} N | {time.perf_counter() - t:.0f}s", flush=True)
        if not np.isfinite(x).all(): print("BLEW UP at step", i + 1); break
out = dict(device=str(wp.get_device()), steps=n, worst_mm=worst, mujoco_steps_per_s=rec["cpu_mid"], versions=[mujoco.__version__, wp.__version__], speed={})
for k in WORLDS:
    try:
        mw, dw = make(k, True); go = stepper(mw, dw); wp.synchronize(); t = time.perf_counter()
        for i in range(N):
            dw.ctrl.assign(np.tile(C[MID + i], (k, 1))); go()
        wp.synchronize(); r = k * N / (time.perf_counter() - t); x = dw.flexvert_xpos.numpy()
        e = 1e3 * np.linalg.norm(x - X[MID + N - 1], axis=2).max(); out["speed"][k] = [r, float(e)]
        print(f"{k} pots at once: {r:.0f} steps/s in total, {r / rec['cpu_mid']:.1f}x one CPU core here, worst difference {e:.3f} mm", flush=True)
    except Exception as e:
        print(k, "pots failed:", type(e).__name__, str(e)[:200]); break
print("RESULT", json.dumps(out))
