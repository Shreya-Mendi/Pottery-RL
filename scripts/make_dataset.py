"""Step 2: Dryad pottery outlines (doi 10.5061/dryad.9ghx3ffpv, CC0) -> data/processed/throw_bench.parquet.

Cleaning, and nothing else:
  1. Radii are |x|, since some outlines were traced clockwise and come out negative.
  2. An outline that repeats an earlier one in the same throw at the same time stamp is dropped, then rows are time-sorted.
  3. A first outline enclosing less volume than the clay itself is kept but marked start_suspect.
Split is by potter, stratified by community, so no potter appears in two splits.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clay_profile import bench  # noqa: E402
from src.clay_profile.dryad_mat import read_pottery_table  # noqa: E402

RAW = ROOT / "data/raw/dryad/Pottery_Morphogenesis_Data.mat"
SHA256 = "c3879245cfff295e5d3cd44d5db98c8076997d4a944bb15ef4328fe6249f024c"
SEED = 0
HELD_OUT = {"test": 2, "val": 1}       # potters per community; the rest train
CLAY_DENSITY = 1.9                     # g/cm3, assumed; only used for the start_suspect flag


def main():
    assert hashlib.sha256(RAW.read_bytes()).hexdigest() == SHA256, "raw file differs from Dryad's published checksum"
    table = read_pottery_table(RAW)
    rows, log = [], dict(raw_throws=len(table), raw_outlines=0, flipped=0, dropped_repeats=0)
    for i, t in enumerate(table):
        shape, kg = re.fullmatch(r"([A-Za-z]+)([\d.]+)kg", t["type"]).groups()
        meta = dict(throw_id=i, potter=t["potter"], community=re.match(r"[A-Za-z]+", t["potter"])[0],
                    shape=shape.lower(), clay_kg=float(kg), trial=t["trial"])
        got, seen = [], set()
        for o, s in zip(t["outlines"], t["times"], strict=True):
            r, h = bench.outer_radius(o)
            log["raw_outlines"] += 1; log["flipped"] += int(o[:, 1].argmax() > 0 and o[np.flatnonzero(np.diff(o[:, 1]) > 1e-9)[5], 0] < 0)
            key = (round(s, 6), r.round(9).tobytes())
            if key in seen:
                log["dropped_repeats"] += 1; continue
            seen.add(key); got.append((s, r, h))
        got.sort(key=lambda x: x[0])
        for k, (s, r, h) in enumerate(got):
            v = bench.outer_volume(r, h)
            rows.append(dict(meta, step=k, n_steps=len(got), time_s=s, height_cm=h, r_cm=r, outer_volume_cm3=v))
    df = pd.DataFrame(rows)
    first = df[df.step == 0].set_index("throw_id")
    df["start_suspect"] = df.throw_id.map(first.outer_volume_cm3 < first.clay_kg * 1000 / CLAY_DENSITY)

    rng, split = np.random.default_rng(SEED), {}
    for _, names in df.groupby("community").potter.unique().items():
        order = list(rng.permutation(sorted(names)))
        for s, n in HELD_OUT.items():
            split.update({p: s for p in order[:n]}); order = order[n:]
        split.update({p: "train" for p in order})
    df["split"] = df.potter.map(split)

    bench.PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(bench.PATH, index=False)
    m, th = bench.moves(df), bench.throws(df)
    log.update(throws=len(th), outlines=len(df), moves=len(m), start_suspect_throws=int(th.start_suspect.sum()),
               potters={s: sorted(p for p in split if split[p] == s) for s in ("train", "val", "test")},
               throws_per_split=th.split.value_counts().to_dict(), moves_per_split=m.split.value_counts().to_dict())
    (ROOT / "data/outputs/02_dataset.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
