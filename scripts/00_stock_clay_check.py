"""Step 0 check: does the stock clay scene run, and does the dent stay after the press lifts?"""
import json, time
from pathlib import Path
import mujoco, numpy as np
root = Path(__file__).resolve().parents[1]
m = mujoco.MjModel.from_xml_path(str(root / "scenes/stock/clay.xml"))
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
v0 = d.flexvert_xpos.copy(); top = v0[:, 2] > v0[:, 2].max() - 1e-6
dent = lambda: float((v0[top, 2] - d.flexvert_xpos[top, 2]).max() * 1000)
def run(ctrl, sim_s, budget):
    t = time.time(); n = 0; peak = 0.0
    while n < sim_s / m.opt.timestep and time.time() - t < budget:
        d.ctrl[0] = ctrl; mujoco.mj_step(m, d); n += 1
        if n % 10 == 0: peak = max(peak, dent())
    return n, time.time() - t, peak
r = dict(mujoco=mujoco.__version__, nv=m.nv, verts=len(v0), timestep=m.opt.timestep)
# gear=-1, so positive ctrl presses down and negative lifts
for name, c in (("press", 60.0), ("release", -60.0)):
    n, w, p = run(c, 1.5, 25)
    r[name] = dict(ctrl=c, steps=n, sim_s=round(n*m.opt.timestep, 3), steps_per_s=round(n/w, 1),
                   peak_dent_mm=round(p, 2), end_dent_mm=round(dent(), 2), joint_deg=round(float(np.degrees(d.qpos[0])), 1),
                   contacts=int(d.ncon))
r["finite"] = bool(np.isfinite(d.qpos).all()); r["warnings"] = [int(w.number) for w in d.warning]
(root / "data/outputs").mkdir(parents=True, exist_ok=True)
(root / "data/outputs/00_stock_clay.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
