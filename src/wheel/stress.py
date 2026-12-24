"""Von Mises stress in a pot under its own weight, and optionally spin: an axisymmetric elastic model of its cross-section.

Same idea as Gandon et al. 2011 (J. Archaeol. Sci. 38:1080), whose clay values and wall thicknesses are used here.
Nine-node quadrilaterals, pinned to the wheel. SI units; stresses in Pa.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

RHO, YOUNG, POISSON, YIELD, G = 1950.0, 3.0e6, 0.3, 18.0e3, 9.81
# Table 2, mm: middle of the base, then wall bottom, middle, top. Finished French pots.
WALL = {("cylinder", .75): (7.3, 10.5, 6.5, 5.2), ("cylinder", 2.25): (9.7, 14.7, 8.9, 6.4),
        ("bowl", .75): (9.7, 18.2, 8.5, 6.4), ("bowl", 2.25): (12.3, 27.3, 11.7, 7.8),
        ("sphere", .75): (6.4, 15.4, 6.5, 6.8), ("sphere", 2.25): (9.1, 21.8, 8.0, 8.9),
        ("vase", .75): (6.6, 14.2, 9.0, 6.9), ("vase", 2.25): (8.9, 20.5, 11.1, 8.8)}


def section(r, h, wall, floor, scale=1.0):
    """Outer radius r at equal heights up to h, wall = thickness normal to the surface at (bottom, middle, top).
    Returns heights, outer and inner radius. The inner surface starts at the floor."""
    z = np.linspace(0, h, 401); ro = np.interp(z, np.linspace(0, h, len(r)), r)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(ro), np.diff(z)))]; s /= s[-1]
    k = np.ones(21) / 21; slope = np.convolve(np.pad(np.gradient(ro, z), 10, "edge"), k, "valid")
    t = scale * np.interp(s, [0, .5, 1], wall) * np.hypot(1, slope)      # measured normal to the wall, used horizontally
    ri = np.maximum(ro - t, 1e-3)
    ri[z < floor] = np.interp(floor, z, ri)
    return z, ro, ri


def volume(z, ro, ri, floor):
    hollow = np.where(z < floor, 0, ri ** 2)
    return float(np.trapezoid(np.pi * (ro ** 2 - hollow), z))


def fit_wall(r, h, wall, floor, clay_kg, rho=RHO):
    """Scale the wall so the clay adds up to the pot's mass. Returns the scale."""
    lo, hi = .1, 12.0
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if volume(*section(r, h, wall, floor, m), floor) < clay_kg / rho else (lo, m)
    return (lo + hi) / 2


def _shape(x):
    n = np.array([x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2]); d = np.array([x - .5, -2 * x, x + .5])
    return n, d


def _tables(pts):
    N, dN = [], []
    for a in pts:
        for b in pts:
            (na, da), (nb, db) = _shape(a), _shape(b)
            N.append(np.outer(na, nb).ravel()); dN.append([np.outer(da, nb).ravel(), np.outer(na, db).ravel()])
    return np.array(N), np.array(dN)


def solve(X, el, fixed, rho=RHO, omega=0.0, E=YOUNG, nu=POISSON, traction=None):
    """X nodes (r, z), el nine nodes per element. Returns stress points (r, z) and (srr, szz, stt, srz) there."""
    P = X[el]; c = E / ((1 + nu) * (1 - 2 * nu))
    D = c * np.array([[1 - nu, nu, nu, 0], [nu, 1 - nu, nu, 0], [nu, nu, 1 - nu, 0], [0, 0, 0, (1 - 2 * nu) / 2]])

    def B_at(N, dN):
        J = np.einsum("an,enx->eax", dN, P); det = np.linalg.det(J); g = np.linalg.solve(J, np.broadcast_to(dN, (len(P), 2, 9)))
        r = P[..., 0] @ N; B = np.zeros((len(P), 4, 18))
        B[:, 0, ::2] = g[:, 0]; B[:, 1, 1::2] = g[:, 1]; B[:, 2, ::2] = N / r[:, None]
        B[:, 3, ::2], B[:, 3, 1::2] = g[:, 1], g[:, 0]
        return B, np.abs(det), r

    g3, w3 = np.polynomial.legendre.leggauss(3); W = np.outer(w3, w3).ravel(); K = np.zeros((len(el), 18, 18)); F = np.zeros((len(el), 18))
    for N, dN, w in zip(*_tables(g3), W):
        B, det, r = B_at(N, dN); v = 2 * np.pi * r * det * w
        K += np.einsum("eia,ij,ejb,e->eab", B, D, B, v, optimize=True)
        F[:, 1::2] -= rho * G * v[:, None] * N; F[:, ::2] += rho * omega ** 2 * (r * v)[:, None] * N
    dof = np.stack([2 * el, 2 * el + 1], -1).reshape(len(el), 18); n = 2 * len(X)
    A = coo_matrix((K.ravel(), (np.repeat(dof, 18, 1).ravel(), np.tile(dof, (1, 18)).ravel())), (n, n)).tocsr()
    f = np.bincount(dof.ravel(), F.ravel(), n)
    if traction is not None:
        f += traction
    free = np.setdiff1d(np.arange(n), fixed); u = np.zeros(n); u[free] = spsolve(A[free][:, free], f[free])
    pts, out = [], []
    for N, dN in zip(*_tables(np.polynomial.legendre.leggauss(2)[0])):
        B, _, r = B_at(N, dN); pts.append(np.c_[r, P[..., 1] @ N]); out.append(np.einsum("ij,ejb,eb->ei", D, B, u[dof]))
    return np.concatenate(pts), np.concatenate(out), u


def von_mises(s, paper=False):
    """paper=True is the formula printed in Gandon et al., which leaves out the hoop stress."""
    a, b, c, t = s.T; c = 0 * c if paper else c
    return np.sqrt(((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) / 2 + 3 * t ** 2)


def grid(lines_in, lines_out, z, nt):
    """Structured nine-node mesh between two curves given at the (odd number of) node heights z."""
    a = np.linspace(0, 1, 2 * nt + 1); nz = len(z)
    X = np.stack([lines_in[:, None] * (1 - a) + lines_out[:, None] * a, np.repeat(z[:, None], len(a), 1)], -1)
    i = np.arange(0, nz - 2, 2); j = np.arange(0, 2 * nt - 1, 2); I, J = (q.ravel() for q in np.meshgrid(i, j, indexing="ij"))
    el = np.stack([(I + p) * len(a) + J + q for q in range(3) for p in range(3)], 1)
    return X.reshape(-1, 2), el


def mesh(z, ro, ri, floor, size=.002):
    nf, nw = max(2, round(floor / size)), max(4, round((z[-1] - floor) / size))
    zz = np.r_[np.linspace(0, floor, 2 * nf + 1), np.linspace(floor, z[-1], 2 * nw + 1)[1:]]
    o, i = np.interp(zz, z, ro), np.interp(zz, z, ri); i[:2 * nf + 1] = i[2 * nf]
    X1, e1 = grid(i, o, zz, max(3, round(np.mean(o - i) / size)))
    zf = zz[:2 * nf + 1]; X2, e2 = grid(0 * zf + 1e-6, i[:2 * nf + 1], zf, max(3, round(i[0] / size)))
    X = np.vstack([X1, X2]); el = np.vstack([e1, e2 + len(X1)])
    _, first, inv = np.unique(np.round(X, 8), axis=0, return_index=True, return_inverse=True)
    return X[first], inv.ravel()[el]


def pot_stress(r, h, wall, floor, scale=1.0, omega=0.0, size=.002, slip=False, **kw):
    X, el = mesh(*section(r, h, wall, floor, scale), floor, size)
    b = np.flatnonzero(X[:, 1] < 1e-9); ax = np.flatnonzero(X[:, 0] < 2e-6)
    fixed = np.unique(np.r_[2 * b + 1, 2 * ax, [] if slip else 2 * b]).astype(int)
    p, s, _ = solve(X, el, fixed, omega=omega, **kw)
    return p, s


def peak(r, h, wall, floor, scale=1.0, omega=0.0, size=.001, paper=False, **kw):
    """Highest Von Mises stress in the wall (Pa) and where (r, z). Counts only clay more than 2 mm above the floor: the glued
    bottom corner is a mathematical singularity whose stress grows without limit as the mesh gets finer."""
    p, s = pot_stress(r, h, wall, floor, scale, omega, size, **kw)
    v = np.where(p[:, 1] > floor + .002, von_mises(s, paper), 0); i = v.argmax()
    return v[i], p[i]
