"""Render one throw to an animated GIF, played at 3x. Usage: 01_physics_video.py firm|soft"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco  # noqa: E402
from PIL import Image  # noqa: E402
from src.wheel import trials  # noqa: E402
from src.wheel.scene import Clay  # noqa: E402

name = sys.argv[1]
os.chdir(ROOT / "data/outputs")
w = trials.Wheel(Clay(yield_stress={"firm": 20e3, "soft": 10e3}[name]))
w.cam = mujoco.Renderer(w.m, 360, 480)
r = trials.pull(w.c, [.013, .011, .009, .007], wheel=w)
im = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=96) for f in w.frames[::5]]
im[0].save(f"01_pull_{name}.gif", save_all=True, append_images=im[1:], duration=67, loop=0)
for i, q in enumerate((0, .55, 1)):
    Image.fromarray(w.frames[int(q * (len(w.frames) - 1))]).save(f"/private/tmp/claude-501/s/485182713304/scratchpad/{name}_{i}.png")
for p in r["passes"]:
    print(name, p["gap"], p["ok"], "H", p["height"], "wobble", p["wobble"], "J", p["J_min"])
print(name, len(w.frames), "frames")
