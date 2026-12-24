"""Clay ring on a motorised wheel, with an outside and an inside finger.

The clay is a tetrahedral flex whose bottom ring is pinned to the wheel. SI units.
Yield is given as a stress (Pa) and converted to MuJoCo's yield *strain* by dividing by Young's modulus.
"""
from dataclasses import dataclass
import mujoco
import numpy as np


@dataclass
class Clay:
    r_out: float = 0.050
    wall: float = 0.015
    height: float = 0.060
    n_theta: int = 24
    n_r: int = 1          # elements through the wall
    n_z: int = 6
    density: float = 1900.0
    young: float = 1.0e6
    yield_stress: float = 10.0e3   # 0 = purely elastic
    poisson: float = 0.0
    damping: float = 0.01
    friction: float = 0.2          # finger on wet clay


def ring_mesh(c: Clay):
    """Points indexed (theta, r, z) and positively oriented tets, six per brick, closed around theta."""
    nr, nz = c.n_r + 1, c.n_z + 1
    idx = lambda t, r, z: (t % c.n_theta) * nr * nz + r * nz + z
    th = 2 * np.pi * np.arange(c.n_theta) / c.n_theta
    rad = np.linspace(c.r_out - c.wall, c.r_out, nr)
    zz = np.linspace(0, c.height, nz)
    T, R, Z = np.meshgrid(th, rad, zz, indexing="ij")
    pts = np.stack([R * np.cos(T), R * np.sin(T), Z], -1).reshape(-1, 3)
    paths = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    tets = []
    for t in range(c.n_theta):
        for r in range(c.n_r):
            for z in range(c.n_z):
                for p in paths:
                    o = np.array([t, r, z]); tet = [idx(*o)]
                    for ax in p:
                        o = o.copy(); o[ax] += 1; tet.append(idx(*o))
                    tets.append(tet)
    tets = np.array(tets)
    neg = tet_volumes(pts, tets) < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    bottom = np.flatnonzero(pts[:, 2] < 1e-9)
    return pts, tets, bottom


def tet_volumes(p, tets):
    a, b, c, d = (p[tets[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6


def build(c: Clay, dt=0.002, solver="CG", iterations=100, tolerance=1e-6, finger_r=0.008, force=60.0, kp=20000, pts=None,
          mesh=None, outer0=(0.08, 0.05), inner0=(0.0, 0.05), cam=1.0):
    """pts overrides the ring's vertex positions, so a deformed shape can become the new stress-free reference.
    mesh = (pts, tets, pinned ids) replaces the ring altogether. outer0/inner0 are the fingers' (x, z) at zero control."""
    ref, tets, bottom = mesh if mesh is not None else ring_mesh(c)
    pts = ref if pts is None else pts
    mass = c.density * tet_volumes(pts, tets).sum()
    j = lambda a, f="%.6g": " ".join(f % x for x in np.ravel(a))
    ys = c.yield_stress / c.young
    finger = lambda n, xz, col: f"""
    <body name="{n}" pos="{xz[0]} 0 {xz[1]}">
      <joint name="{n}_x" type="slide" axis="1 0 0"/>
      <joint name="{n}_z" type="slide" axis="0 0 1"/>
      <geom name="{n}" type="sphere" size="{finger_r}" mass="0.2" rgba="{col}" condim="3"
            friction="{c.friction} 0.005 0.0001" priority="1" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    </body>"""
    act = "".join(f"""
    <position name="{n}_{a}" joint="{n}_{a}" kp="{kp}" dampratio="1" forcerange="-{f} {f}"/>"""
                  for n in ("outer", "inner") for a, f in (("x", force), ("z", 200)))
    xml = f"""<mujoco model="wheel">
  <option timestep="{dt}" solver="{solver}" iterations="{iterations}" tolerance="{tolerance}" integrator="discrete"/>
  <size memory="200M"/>
  <visual><global offwidth="960" offheight="720"/><headlight ambient=".35 .35 .35" diffuse=".5 .5 .5"/></visual>
  <worldbody>
    <light pos="0.3 -0.4 0.6" dir="-0.4 0.5 -0.8"/>
    <geom type="plane" size="0.5 0.5 0.01" pos="0 0 -0.05" rgba=".75 .77 .8 1" contype="0" conaffinity="0"/>
    <camera name="side" pos="{0.10 * cam} {-0.27 * cam} {0.17 * cam}" xyaxes="0.94 0.34 0 -0.16 0.44 0.88"/>
    <body name="wheel">
      <joint name="spin" type="hinge" axis="0 0 1" armature="0.05"/>
      <geom type="cylinder" size="{0.11 * cam} 0.005" pos="0 0 -0.006" mass="2" rgba=".35 .38 .42 1" contype="0" conaffinity="0"/>
      <geom type="box" size="0.012 0.003 0.001" pos="{0.09 * cam} 0 0" mass="0.001" rgba="1 .8 .2 1" contype="0" conaffinity="0"/>
      <flexcomp name="clay" type="direct" dim="3" point="{j(pts)}" element="{j(tets, '%d')}"
                radius="0.0005" mass="{mass}" rgba=".72 .42 .28 1" flatskin="false">
        <pin id="{j(bottom, '%d')}"/>
        <contact selfcollide="none" condim="3" friction="{c.friction} 0.005 0.0001"/>
        <elasticity young="{c.young}" poisson="{c.poisson}" damping="{c.damping}" yield="{ys}"/>
      </flexcomp>
    </body>{finger("outer", outer0, ".2 .5 .9 1")}{finger("inner", inner0, ".2 .8 .5 1")}
  </worldbody>
  <actuator>
    <velocity name="motor" joint="spin" kv="20"/>{act}
  </actuator>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml), tets


OUTER_X0, INNER_X0, FINGER_Z0 = 0.08, 0.0, 0.05
