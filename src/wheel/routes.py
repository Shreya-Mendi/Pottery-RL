"""The four routes from a throw's first outline to its last (PLAN.md, The comparison). Each is a list of (radii cm, height cm) targets,
the first outline left out and the last included.

a straight: the last outline only. b even: evenly spaced steps. d potter: the real steps.
c planned: radius and height may progress at different rates, on a grid that contains route b. It has as many steps as the potter, none bigger
than the potter's biggest, and the lowest possible peak of own-weight stress over its in-between shapes; ties go to the most even steps.
"""
import numpy as np

from . import stress as S
from .pot import outline_error

GRID, PTS = 12, 60          # at least this many progress levels; points per outline when screening steps


def own_weight(r, h, shape, kg, size=.002):
    """Peak own-weight stress over yield, with step 4's main wall. inf if the outline cannot hold the clay."""
    r, h, w = np.asarray(r) / 100, h / 100, np.array(S.WALL[shape, kg]) / 1000; fl, tab = w[0], w[1:]
    if np.trapezoid(np.pi * r ** 2, np.linspace(0, h, len(r))) < 1.02 * kg / S.RHO:
        return np.inf
    b = np.clip(2 - S.fit_wall(r, h, tab, fl, kg), 0, 1); q = b * tab + (1 - b) * tab.mean()
    return S.peak(r, h, q, fl, S.fit_wall(r, h, q, fl, kg), size=size)[0] / S.YIELD


def even(first, last, n):
    return [(first[0] + f * (last[0] - first[0]), first[1] + f * (last[1] - first[1])) for f in np.arange(1, n + 1) / n]


def biggest_step(shapes):
    return max(outline_error(*a, *b) for a, b in zip(shapes, shapes[1:]))


def distances(shapes):
    """outline_error between every pair, on fewer points."""
    u = np.linspace(0, 1, PTS); P = np.array([np.c_[np.interp(u, np.linspace(0, 1, len(r)), r), u * h] for r, h in shapes]); D = np.zeros((len(P),) * 2)
    for i in range(len(P) - 1):
        d = np.linalg.norm(P[i][None, :, None] - P[i + 1:, None], axis=3); D[i, i + 1:] = (d.min(1).mean(1) + d.min(2).mean(1)) / 2
    return D + D.T


def plan(first, last, n, cap, shape, kg):
    """Route c with n steps of at most cap (cm). Returns (targets, highest in-between stress over yield)."""
    if n == 1:
        return [last], 0.0
    m = n * int(np.ceil(GRID / n)); g = np.arange(m + 1) / m; mix = lambda a, b: (first[0] + a * (last[0] - first[0]), first[1] + b * (last[1] - first[1]))
    shapes = [mix(a, b) for a in g for b in g]; s = np.array([own_weight(*x, shape, kg) for x in shapes]); D = distances(shapes); N = len(shapes)
    lim = cap
    for _ in range(12):                              # screening uses few points, so tighten until the exact steps respect the cap
        near = D <= lim

        def reach(top):
            ok = s <= top; on = np.zeros(N, bool); on[0] = True
            for _ in range(n - 1):
                on = near[on].any(0) & ok
                if not on.any():
                    return False
            return bool(near[on, -1].any())
        tops = np.unique(s[np.isfinite(s)]); lo, hi = 0, len(tops) - 1
        if not reach(tops[-1]):
            break
        while lo < hi:
            mid = (lo + hi) // 2; lo, hi = (lo, mid) if reach(tops[mid]) else (mid + 1, hi)
        cost = np.where(near, D ** 2, np.inf); bad = s > tops[lo]; c = np.full(N, np.inf); c[0] = 0; back = []
        for k in range(n):
            q = c[:, None] + cost; b = q.argmin(0); c = q[b, np.arange(N)]; back.append(b)
            if k < n - 1:
                c[bad] = np.inf
        path = [N - 1]
        for b in back[::-1]:
            path.append(int(b[path[-1]]))
        way = [shapes[i] for i in path[::-1]]
        if biggest_step(way) <= cap + 1e-9:
            return way[1:], float(max(s[i] for i in path[1:-1]))
        lim *= .98
    raise ValueError("no route on the grid keeps every step under the cap")


def routes(g):
    """g: one throw's outlines in order (bench.load rows). Returns {a, b, c, d}."""
    real = [(np.asarray(q.r_cm), float(q.height_cm)) for q in g.itertuples()]; n = len(real) - 1; q = g.iloc[0]
    return dict(a=[real[-1]], b=even(real[0], real[-1], n), c=plan(real[0], real[-1], n, biggest_step(real), q["shape"], q.clay_kg)[0], d=real[1:])
