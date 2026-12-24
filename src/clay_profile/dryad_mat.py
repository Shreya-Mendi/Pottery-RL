"""Read `Pottery_Data` (a MATLAB table) from the Dryad .mat file without MATLAB.

scipy cannot decode MATLAB tables. Their columns are stored in a hidden second element of the file, which is itself
a small MAT file, so this unwraps that element and lets scipy parse it.
"""
import io
import struct
import zlib

import numpy as np
from scipy.io.matlab._mio5 import MatFile5Reader

COLUMNS = ["Potter", "Type", "Trial", "Outline", "Time"]


def _elements(raw):
    off = 128
    while off < len(raw):
        kind, n = struct.unpack("<II", raw[off:off + 8])
        yield zlib.decompress(raw[off + 8:off + 8 + n]) if kind == 15 else raw[off:off + 8 + n]
        off += 8 + n


def _strings(node):
    if isinstance(node, np.ndarray):
        if node.dtype.kind == "U":
            yield from (str(s) for s in node.ravel())
        elif node.dtype == object:
            for x in node.ravel():
                yield from _strings(x)


def read_pottery_table(path):
    """List of dicts, one per throw: potter, type, trial, outlines [(n, 2) cm], times [s]."""
    hidden = max(_elements(open(path, "rb").read()), key=len)
    at = hidden.find(b"\x00\x01IM")
    if at < 0:
        raise ValueError("no hidden MATLAB table storage found")
    r = MatFile5Reader(io.BytesIO(b"MATLAB 5.0 MAT-file".ljust(124) + b"\x00\x01IM" + hidden[at + 8:]))
    r.initialize_read(); r.mat_stream.seek(128)
    head, _ = r.read_var_header()
    cells = r.read_var_array(head, process=False)["MCOS"].ravel()[0]
    cells = np.asarray(cells["_ObjectMetadata"] if cells.dtype.names else cells[0]["_ObjectMetadata"]).ravel()
    if cells.size == 1:
        cells = cells[0].ravel()
    data = next(c for c in cells if isinstance(c, np.ndarray) and c.dtype == object and c.size == len(COLUMNS)
                and isinstance(c.ravel()[0], np.ndarray) and c.ravel()[0].shape[0] > 100).ravel()
    if not any(list(_strings(c))[:5] == COLUMNS for c in cells):
        raise ValueError(f"column names are not {COLUMNS}")
    one = lambda x: x.ravel()[0]
    P, T, K, O, S = (np.asarray(c).ravel() for c in data)
    return [dict(potter=str(one(P[i])), type=str(one(T[i])), trial=int(K[i]),
                 outlines=[np.asarray(o, float) for o in O[i].ravel()],
                 times=[float(one(t)) if t.size else np.nan for t in S[i].ravel()]) for i in range(len(P))]
