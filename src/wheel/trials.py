"""Scripted finger trials used by the step 1 physics check. Lengths in results are mm, forces N."""
import time
import mujoco
import numpy as np
from .scene import FINGER_Z0, INNER_X0, OUTER_X0, build, tet_volumes

FINGER_R = 0.008


class Wheel:
    def __init__(self, clay, rpm=100, **kw):
        self.c, self.kw, self.om = clay, kw, rpm * 2 * np.pi / 60
        self.steps, self.wall_s, self.fmax, self.frames, self.cam = 0, 0.0, 0.0, [], None
        self.warned = 0
        self._load(None)
        self.v_start = self.v0.sum()

    def _load(self, pts, spin=0.0):
        self.m, self.tets = build(self.c, pts=pts, **self.kw)
        self.d = mujoco.MjData(self.m)
        self.d.qvel[0] = self.d.ctrl[0] = spin
        mujoco.mj_forward(self.m, self.d)
        self.v0 = tet_volumes(self.d.flexvert_xpos, self.tets)

    @property
    def grid(self):
        """Vertices in the wheel's frame, shaped (theta, r, z, 3)."""
        a = -self.d.qpos[0]; ca, sa = np.cos(a), np.sin(a)
        p = self.d.flexvert_xpos @ np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1.0]])
        return p.reshape(self.c.n_theta, self.c.n_r + 1, self.c.n_z + 1, 3)

    def radii(self):
        p = self.grid
        return np.hypot(p[..., 0], p[..., 1]).mean(0)

    def J(self):
        return tet_volumes(self.d.flexvert_xpos, self.tets) / self.v0

    def ok(self):
        return bool(np.isfinite(self.d.qpos).all() and self.J().min() > 0)

    def height(self):
        return float(self.grid[:, :, -1, 2].mean())

    def move(self, ox, ix, z, T, fps=0):
        """Glide both fingers to a target. Returns False as soon as any tet inverts."""
        d, m = self.d, self.m
        s = d.ctrl.copy(); e = np.array([self.om, ox - OUTER_X0, z - FINGER_Z0, ix - INNER_X0, z - FINGER_Z0])
        n = max(1, int(round(T / m.opt.timestep))); t = time.perf_counter()
        good = True
        for i in range(n):
            d.ctrl[:] = s + (e - s) * (i + 1) / n
            mujoco.mj_step(m, d); self.steps += 1
            self.fmax = max(self.fmax, abs(d.actuator_force[1]), abs(d.actuator_force[3]))
            if self.cam is not None and int(d.time * 25) != int((d.time - m.opt.timestep) * 25):
                self.cam.update_scene(d, "side"); self.frames.append(self.cam.render())
            if i % 25 == 0 and not self.ok():
                good = False; break
        self.wall_s += time.perf_counter() - t
        self.warned = max(self.warned, int(sum(w.number for w in d.warning)))
        return good and self.ok()

    def rereference(self):
        """Make the current shape the new stress-free shape (drops the small leftover elastic stress)."""
        self._load(self.grid.reshape(-1, 3).copy(), spin=self.d.qvel[0])

    def shape(self):
        r = self.radii(); p = self.grid
        rr = np.hypot(p[:, -1, :, 0], p[:, -1, :, 1])
        return dict(height=round(1e3 * self.height(), 1), r_out=(1e3 * r[-1]).round(1).tolist(),
                    wall=(1e3 * (r[-1] - r[0])).round(1).tolist(), wobble=round(float(1e3 * np.ptp(rr, 0).max()), 2),
                    volume=round(float(tet_volumes(self.d.flexvert_xpos, self.tets).sum() / self.v_start), 3),
                    J_min=round(float(self.J().min()), 3))

    def stats(self):
        return dict(nv=self.m.nv, steps_per_s=round(self.steps / self.wall_s), fmax=round(float(self.fmax), 1),
                    realtime=round(self.steps * self.m.opt.timestep / self.wall_s, 2), warnings=self.warned)


def spin(clay, rpm, T=5.0, **kw):
    w = Wheel(clay, rpm, **kw); r0 = w.radii(); h0 = w.height()
    ok = w.move(OUTER_X0, INNER_X0, FINGER_Z0, 0.5) and w.move(OUTER_X0, INNER_X0, FINGER_Z0, T)
    return dict(ok=ok, max_dr=round(float(1e3 * abs(w.radii() - r0).max()), 3), dh=round(1e3 * (w.height() - h0), 3),
                **w.shape(), **w.stats())


def press(clay, depth, z=0.03, support=False, **kw):
    """Outside finger pushes in by `depth`, holds, backs off. kept = share of the peak groove that stays.
    With support, the inside finger backs the wall one wall-thickness behind it, like a potter's other hand."""
    w = Wheel(clay, **kw); r0 = w.radii()[-1]; x = clay.r_out + FINGER_R; far = OUTER_X0
    xi = clay.r_out - clay.wall - FINGER_R; i0, i1 = (xi - .004, xi - depth) if support else (0, 0)
    groove = lambda: float(1e3 * (r0 - w.radii()[-1]).max())
    ok = w.move(x + .004, i0, z, .6) and w.move(x - depth, i1, z, 1.2) and w.move(x - depth, i1, z, 1.2)
    a = groove(); ok = ok and w.move(far, 0, z, .3) and w.move(far, 0, z, .8); b = groove()
    return dict(ok=ok, pressed=round(a, 2), after=round(b, 2), kept=round(b / a, 2) if a > 0 else None, **w.shape(), **w.stats())


def belly(clay, out, z=0.035, T=8.0, **kw):
    """Hold the wall lightly between both fingers at mid height and carry it outward by `out`."""
    w = Wheel(clay, **kw); r0 = w.radii()[-1]; mid = clay.r_out - clay.wall / 2; g = clay.wall / 2 + FINGER_R
    ok = w.move(mid + g + .003, mid - g - .003, z, .6) and w.move(mid + g, mid - g, z, .4)
    ok = ok and w.move(mid + g + out, mid - g + out, z, T)
    ok = ok and w.move(mid + g + out + .02, mid - g, z, .4) and w.move(mid + g + out + .02, mid - g - .01, z, .6)
    return dict(ok=ok, widened=round(float(1e3 * (w.radii()[-1] - r0).max()), 2), asked=1e3 * out, **w.shape(), **w.stats())


def pull(clay, gaps, speed=0.012, reref=False, wheel=None, **kw):
    """Pinch the wall between both fingers and drag it up, one pass per gap (m)."""
    w = wheel or Wheel(clay, **kw); passes, ok = [], w.move(.07, .01, .012, .6)
    for g in gaps:
        r = w.radii()[:, 1]; mid = r.mean(); half = np.ptp(r) / 2; h = w.height(); fr = FINGER_R
        ok = (w.move(mid + half + fr + .003, mid - half - fr - .003, .012, .4)
              and w.move(mid + g / 2 + fr, mid - g / 2 - fr, .012, .8)
              and w.move(mid + g / 2 + fr, mid - g / 2 - fr, h + .004, (h - .008) / speed)
              and w.move(mid + .03, mid - .03, h + .02, .4))
        passes.append(dict(gap=1e3 * g, ok=ok, **w.shape()))
        if not ok:
            break
        if reref:
            w.rereference(); w.move(mid + .03, mid - .03, .012, .5)
        else:
            w.move(mid + .03, mid - .03, .012, .5)
    good = [p for p in passes if p["ok"]]
    return dict(ok=ok, best_height=good[-1]["height"] if good else None, last_ok_gap=good[-1]["gap"] if good else None,
                passes=passes, **w.stats())
