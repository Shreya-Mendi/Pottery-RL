"""A real pot on the wheel: outline in, outline out.

The data records only the outer surface, so the inside is inferred: a flat floor and a wall that together hold the right mass
of clay. The wall is either uniform or follows a measured bottom/middle/top profile. SI units here; the dataset is in cm.
"""
import time
from dataclasses import replace

import mujoco
import numpy as np

from . import stress
from .scene import Clay, build, tet_volumes

FLOOR = 0.010        # assumed floor thickness
HOLE = 0.010         # small hole at the floor's centre, which avoids sliver elements there
FINGER_R = 0.012


def wall_for(r, h, volume, floor=FLOOR):
    """Horizontal wall thickness that gives the outline (r at equal heights, height h) this clay volume."""
    z = np.linspace(0, h, 401); ro = np.interp(z, np.linspace(0, h, len(r)), r)
    def vol(w):
        ri = np.clip(ro - w, 0, None); ri[z < floor] = 0
        return np.trapezoid(np.pi * (ro ** 2 - ri ** 2), z)
    lo, hi = 0.0, float(ro.max())
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if vol(mid) < volume else (lo, mid)
    return hi


class Pot:
    """Holds the clay between moves as a (theta, r, z) wall grid; every move runs in a freshly meshed simulation, so the
    current shape is always the stress-free reference (drops leftover elastic stress, about 1-2% strain)."""

    def __init__(self, r, h, clay_kg, clay=Clay(), rpm=150, n_theta=32, cell=0.010, floor=FLOOR, profile=None, slow_from=None, **sim):
        """profile: wall thickness ratios at (bottom, middle, top), or None for a uniform wall.
        slow_from: radius (m) beyond which the wheel slows to keep the pot's surface speed constant, or None for a fixed wheel."""
        self.clay, self.volume, self.om, self.floor = replace(clay, n_theta=n_theta), clay_kg / clay.density, rpm * 2 * np.pi / 60, floor
        self.profile, self.slow_from = profile, slow_from
        self.cell, self.sim = cell, dict(finger_r=FINGER_R, cam=2.0, **sim)
        self.steps, self.wall_s, self.sim_s, self.fmax, self.frames, self.film = 0, 0.0, 0.0, 0.0, [], None
        nz = max(3, int(round((h - floor) / cell)))
        z = np.r_[0, np.linspace(floor, h, nz + 1)]
        ro = np.interp(z, np.linspace(0, h, len(r)), r)
        ri = np.maximum(ro - self.wall(r, h, z), 1.6 * HOLE); ri[0] = ri[1]
        th = 2 * np.pi * np.arange(n_theta) / n_theta
        self.W = np.stack([np.stack([rr * np.cos(th)[:, None], rr * np.sin(th)[:, None], np.tile(z, (n_theta, 1))], -1)
                           for rr in (ri, ro)], 1)          # theta, inner/outer, z, xyz

    def wall(self, r, h, z):
        """Horizontal wall thickness at heights z for outline (r, h) holding this pot's clay.
        profile is the finished pot's (bottom, middle, top) in m. It fades to a uniform wall for shapes whose wall is still twice
        as thick, because the measured pattern belongs to finished pots and makes jagged walls on early squat shapes."""
        u = wall_for(r, h, self.volume, self.floor)
        if self.profile is None:
            return np.full(np.shape(z), u)
        zz = np.linspace(0, h, 401); ro = np.interp(zz, np.linspace(0, h, len(r)), r); up = zz >= self.floor
        s = np.r_[0, np.cumsum(np.hypot(np.diff(ro), np.diff(zz)))]; s /= s[-1]; prof = np.asarray(self.profile)
        b = np.clip(2 - u / np.interp(s[up], [0, .5, 1], prof).mean(), 0, 1)
        t = 1 - b + b * np.interp(s, [0, .5, 1], prof / prof.mean())
        def vol(k):
            ri = np.maximum(ro - k * t, 0); ri[~up] = 0
            return np.trapezoid(np.pi * (ro ** 2 - ri ** 2), zz)
        lo, hi = 0.0, 3 * float(ro.max())
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if vol(mid) < self.volume else (lo, mid)
        return np.interp(z, zz, hi * t)

    def spin(self, r):
        """Wheel speed (rad/s) for a pot with outer radii r."""
        return self.om * (1 if self.slow_from is None else min(1.0, self.slow_from / np.max(r)))

    def mesh(self):
        nt, _, nz, _ = self.W.shape
        wall = lambda t, r, z: (t % nt) * 2 * nz + r * nz + z
        base = self.W.reshape(-1, 3)
        # floor: rings between the centre hole and the wall's inner nodes at the two lowest levels
        fr = [0.0, 0.5]; extra = []
        th = 2 * np.pi * np.arange(nt) / nt
        for t in range(nt):
            for q in fr:
                for z in (0, 1):
                    a = np.array([HOLE * np.cos(th[t]), HOLE * np.sin(th[t]), [0, self.floor][z]])
                    extra.append(a + q * (self.W[t, 0, z] - a))
        fl = lambda t, r, z: wall(t, 0, z) if r == len(fr) else len(base) + (t % nt) * 2 * len(fr) + r * 2 + z
        pts = np.vstack([base, extra])
        bricks = [(wall, t, 0, z) for t in range(nt) for z in range(nz - 1)] + [(fl, t, r, 0) for t in range(nt) for r in range(len(fr))]
        tets = []
        for f, t, r, z in bricks:
            for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
                o = [t, r, z]; tet = [f(*o)]
                for ax in p:
                    o[ax] += 1; tet.append(f(*o))
                tets.append(tet)
        tets = np.array(tets); neg = tet_volumes(pts, tets) < 0
        tets[neg] = tets[neg][:, [0, 2, 1, 3]]
        return pts, tets, np.flatnonzero(pts[:, 2] < 1e-7)

    def outline(self, n=51):
        """Mean outer radius at n equal heights, and the height."""
        o = self.W[:, 1]; r, z = np.hypot(o[..., 0], o[..., 1]).mean(0), o[..., 2].mean(0)
        zz = np.linspace(0, z.max(), n); k = np.argsort(z, kind="stable")
        return np.interp(zz, z[k], r[k]), float(z.max())

    def wobble(self):
        o = self.W[:, 1]
        return float(np.ptp(np.hypot(o[..., 0], o[..., 1]), 0).max())

    def trace(self, r, h, speed=0.030, gap=1.0, shift=0.0):
        """Run both fingers up the target outline once, gap times the target wall apart and moved outward by shift (per level of r).
        Returns False if the mesh inverts."""
        om = self.spin(r); speed = speed * om / self.om      # same climb per turn at any wheel speed
        fr = FINGER_R; zt = np.linspace(0, h, len(r))
        z = np.linspace(min(self.floor + fr, h / 2), h, 200); ro = np.interp(z, zt, r + shift)
        dr = np.gradient(np.convolve(np.pad(ro, 10, "edge"), np.ones(21) / 21, "valid"), z)
        w = gap * self.wall(r, h, z); nx, nz = 1 / np.hypot(1, dr), -dr / np.hypot(1, dr)
        out = np.c_[ro + fr * nx, z + fr * nz]
        inn = np.c_[np.maximum(ro - w - fr * nx, 0), np.maximum(z - fr * nz, self.floor + fr)]
        # approach from open space, trace, leave
        rmax = np.hypot(self.W[:, 1, :, 0], self.W[:, 1, :, 1]).max()
        o0 = np.array([max(rmax + fr + .01, out[0, 0]), out[0, 1]]); i0 = np.array([0.0, inn[0, 1]])
        turn = .8 * self.om / om
        T = np.r_[0, turn, turn + (z[1:] - z[0]) / speed]; T = np.r_[T, T[-1] + .3]
        path = np.c_[np.vstack([o0, out, out[-1] + [.02, .01]]), np.vstack([i0, inn, inn[-1] + [-.01, .02]])]
        mesh = self.mesh()
        m = build(self.clay, mesh=mesh, outer0=tuple(o0), inner0=tuple(i0), **self.sim)[0]; d = mujoco.MjData(m)
        d.qvel[0] = d.ctrl[0] = om; mujoco.mj_forward(m, d)
        v0 = tet_volumes(d.flexvert_xpos, mesh[1]); dt = m.opt.timestep; ok = True; t0 = time.perf_counter()
        n = int(T[-1] / dt); home = path[0]
        ctrl = np.stack([np.interp(np.arange(n) * dt, T, path[:, j]) - home[j] for j in range(4)], 1)
        lag, qa = [], [m.jnt_qposadr[m.joint(f"{f}_x").id] for f in ("outer", "inner")]
        cam = None
        if self.film:
            cam = mujoco.Renderer(m, 360, 480)
        for i in range(n):
            d.ctrl[1:] = ctrl[i]; mujoco.mj_step(m, d)
            if i * dt > turn and i % 5 == 0:
                lag.append((d.ctrl[1] - d.qpos[qa[0]], d.qpos[qa[1]] - d.ctrl[3]))
            self.fmax = max(self.fmax, abs(d.actuator_force[1]), abs(d.actuator_force[3]))
            if cam and i % self.film == 0:
                cam.update_scene(d, "side"); self.frames.append(cam.render())
            if i % 25 == 0 and not (np.isfinite(d.qpos).all() and (tet_volumes(d.flexvert_xpos, mesh[1]) / v0).min() > 0):
                ok = False; break
        if cam:
            cam.close()
        if lag:      # how far the clay pushes the fingers apart beyond the commanded gap, m
            self.give = float(np.median(-np.sum(lag, 1)))
        self.steps += i + 1; self.wall_s += time.perf_counter() - t0; self.sim_s += (i + 1) * dt; self.nv = m.nv
        if np.isfinite(d.qpos).all():
            a = d.qpos[0]; ca, sa = np.cos(a), np.sin(a)
            p = d.flexvert_xpos[:self.W.size // 3] @ np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
            self.W = p.reshape(self.W.shape)
            if ok:
                self._regrid()
        return ok

    def passes_for(self, r, h, dr=0.004, thin=0.15):
        """How many gentle passes a move needs: at most `dr` of radius change and `thin` log-thinning of the wall each."""
        r0, h0 = self.outline()
        a = np.abs(r0 - r).max() / dr
        mean = lambda r, h: self.wall(r, h, np.linspace(self.floor, h, 50)).mean()
        b = np.log(mean(r0, h0) / mean(r, h)) / thin
        return int(np.clip(np.ceil(max(a, b)), 1, 8))

    def reshape(self, r, h, **kw):
        """Scripted move: ease the target from the current outline to (r, h) over several passes, then repeat the last."""
        r0, h0 = self.outline(); n = self.passes_for(r, h)
        for f in [*(np.arange(1, n + 1) / n), 1.0]:
            if not self.trace(r0 + (r - r0) * f, h0 + (h - h0) * f, **kw):
                return False, n + 1
        return True, n + 1

    def pull(self, r, h, passes=20, dr=0.004, thin=0.15, gap=0.9, tighter=0.0, gap_min=0.6, tol=0.0015, stall=0.0002):
        """Scripted move that replans every pass from the clay's actual outline: a gentle step towards (r, h), until it is within tol
        of it or runs out of passes. When a pass gains less than stall, the pinch closes by `tighter` (a fraction of the target wall)
        down to gap_min; with nothing left to tighten, two such passes in a row end the move."""
        best, idle = outline_error(*self.outline(), r, h), 0
        for k in range(passes):
            r0, h0 = self.outline(); mean = lambda r, h: self.wall(r, h, np.linspace(self.floor, h, 50)).mean()
            f = 1 / max(1, np.abs(r0 - r).max() / dr, abs(np.log(mean(r0, h0) / mean(r, h))) / thin)
            if not self.trace(r0 + (r - r0) * f, h0 + (h - h0) * f, gap=gap):
                return False, k + 1
            e = outline_error(*self.outline(), r, h); gained = best - e; best = min(best, e)
            if e < tol:
                break
            if gained >= stall:
                idle = 0
            elif tighter and gap - tighter >= gap_min - 1e-9:
                gap -= tighter
            else:
                idle += 1
                if idle == 2:
                    break
        self.gap = gap
        return True, k + 1

    def _regrid(self):
        """Untwist in theta and space the levels evenly again, without changing the surface."""
        nt = self.W.shape[0]; th = 2 * np.pi * np.arange(nt) / nt
        r, z = np.hypot(self.W[..., 0], self.W[..., 1]), self.W[..., 2]
        phi = np.arctan2(self.W[..., 1], self.W[..., 0])
        R, Z = np.empty_like(r), np.empty_like(z)
        for s in range(2):
            for k in range(r.shape[2]):
                o = np.argsort(phi[:, s, k])
                R[:, s, k] = np.interp(th, phi[o, s, k], r[o, s, k], period=2 * np.pi)
                Z[:, s, k] = np.interp(th, phi[o, s, k], z[o, s, k], period=2 * np.pi)
        L = np.hypot(np.diff(R[:, 1, 1:]), np.diff(Z[:, 1, 1:])).sum(1).mean()
        nz = max(3, int(round(L / self.cell))); W = np.empty((nt, 2, nz + 2, 3))
        for t in range(nt):
            for s in range(2):
                rr, zz = R[t, s, 1:], Z[t, s, 1:]
                a = np.r_[0, np.cumsum(np.hypot(np.diff(rr), np.diff(zz)))]; q = np.linspace(0, a[-1], nz + 1)
                nr, nzv = np.r_[R[t, s, 0], np.interp(q, a, rr)], np.r_[0, np.interp(q, a, zz)]
                W[t, s] = np.c_[nr * np.cos(th[t]), nr * np.sin(th[t]), nzv]
        self.W = W


def outline_error(r1, h1, r2, h2, n=200):
    """Mean distance between two outer outlines, symmetric, same unit as the input."""
    c = lambda r, h: np.c_[np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(r)), r), np.linspace(0, h, n)]
    a, b = c(np.asarray(r1), h1), c(np.asarray(r2), h2)
    D = np.linalg.norm(a[:, None] - b[None], axis=2)
    return float((D.min(1).mean() + D.min(0).mean()) / 2)
