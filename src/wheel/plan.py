"""The planner of step 7 (CEM): before every pull it makes up short plans, tries them in the ring model, keeps the ones cost.py likes best, makes up new ones near those, and does the first pull of the winner.

A pull is five numbers between 0 and 1 (KNOBS): how far the radius may move, how much height is asked, whether the upper or the lower half gets more of it, how hard the fingers pinch, and whether the outer finger starts low.
Pulls always head for the current in-between shape, so routes still differ only in their shapes. The ranges stay inside what the ring model was fitted on (90% of its pulls: pinch .70 to 1.02, radius .3 to 1.6 cm, height up to +54%).
Where the scripted robot has a stall rule, the planner has the plan "no more pulls in this step". Same limits as the script otherwise: 60 pulls a step, and a step is done within .15 cm.
"""
from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from . import ring
from .many import LOW, PASSES, TOL, Many, at, outline_error

KNOBS = ("move", "climb", "lean", "pinch", "low"); MOVE, CLIMB, LEAN, PINCH = (.002, .016), .5, .8, (.75, 1.05)
SIZE = dict(plans=48, ahead=3, rounds=3, best=8)            # plans per round, pulls per plan, rounds, plans kept to build the next round on
UP = np.linspace(-1, 1, 51)


def ask(m, a, r, h):
    """The five numbers a (B, 5) as a pull on pots m towards (r, h): aim outline, pinch, low start, and the largest radius change in m."""
    r0, h0 = m.outline(); d = r - r0; s = np.abs(d).max(1); most = MOVE[0] * (MOVE[1] / MOVE[0]) ** a[:, 0]
    f = np.minimum(1, most / np.maximum(s, 1e-9))[:, None] * (1 + LEAN * (2 * a[:, 2:3] - 1) * UP); aim = np.clip(d * np.minimum(f, 1), -MOVE[1], MOVE[1])
    return r0 + aim, h0 + np.clip(h - h0, -.05 * h0, CLIMB * a[:, 1] * h0), PINCH[0] + (PINCH[1] - PINCH[0]) * a[:, 3], a[:, 4] > .5, np.abs(aim).max(1)


def look(m, plans, r, h, end_r, end_h, info):
    """Try plans (B, ahead, 5), one per pot of m, towards (r, h). info: pulls, step, steps, made per pot. Returns what cost() sees (cost.py)."""
    B, T = plans.shape[:2]; x = {k: np.zeros((B, T + 1)) for k in ("err", "err_end", "height", "stands", "strange", "wall", "move_cm", "pinch", "pulls")}; x["stands"][:, 0] = x["pinch"][:, 0] = 1
    def see(t):
        r1, h1 = m.outline(); z, w = m.wall_now(); x["err"][:, t], x["err_end"][:, t], x["height"][:, t] = 100 * outline_error(r1, h1, r, h, 80), 100 * outline_error(r1, h1, end_r, end_h, 80), h1 / h
        x["wall"][:, t] = (w / np.maximum(at((z / z[:, -1:])[0], m.wall(r, h)), 1e-4)).min(1); x["pulls"][:, t] = info["pulls"] + t
    see(0)
    for t in range(T):
        ar, ah, pinch, low, move = ask(m, plans[:, t], r, h); risk, strange = m.pull(ar, ah, pinch, low); see(t + 1)
        x["stands"][:, t + 1] = x["stands"][:, t] * (1 - expit(risk + ring.CUT)); x["strange"][:, t + 1], x["move_cm"][:, t + 1], x["pinch"][:, t + 1] = strange, 100 * move, pinch
    return SimpleNamespace(**x, **{k: info[k] for k in ("step", "steps", "made")})


def join(xs):
    return SimpleNamespace(**{k: np.concatenate([vars(x)[k] for x in xs]) for k in vars(xs[0])})


def still(x):
    """The plan "no more pulls in this step": everything stays as it is now. From one row of look()."""
    v = {k: (np.repeat(a[:1, :1], a.shape[1], 1) if a.ndim == 2 else a[:1]) for k, a in vars(x).items()}; return SimpleNamespace(**v)


def judged(cost, x):
    c = np.asarray(cost(x), float)
    if c.shape != x.step.shape or not np.isfinite(c).all():
        raise ValueError(f"cost() must return one finite number per plan: {len(x.step)} wanted, got shape {c.shape}" + ("" if np.isfinite(c).all() else " with inf or nan"))
    return c


def starts(m, r, h, ahead):
    """Plans to begin with: what the scripted robot would ask (its pinch and low start), gentle, twice and four times that."""
    r0, h0 = m.outline(); d = np.abs(r - r0).max(1); low = m.low_share() - m.low_share(r, h) > .05; out = []
    for grow in (1, 2, 4):
        f = np.minimum(1, .004 * grow / np.maximum(d, 1e-9)); a = np.log(np.maximum(.004 * grow, MOVE[0]) / MOVE[0]) / np.log(MOVE[1] / MOVE[0])
        out.append(np.stack([np.full(len(h), a), np.clip((h - h0) * f / h0 / CLIMB, 0, 1), np.full(len(h), .5), np.full(len(h), (.9 - PINCH[0]) / (PINCH[1] - PINCH[0])), low * 1.0], 1)[:, None].repeat(ahead, 1))
    return np.stack(out, 1)                                 # (pots, 3, ahead, 5)


class Planner:
    """Plans for one pot. keep: last winner without its first pull, where the next search starts."""

    def __init__(self, cost, seed=0, **size):
        self.cost, self.rng, self.size, self.keep = cost, np.random.default_rng(seed), {**SIZE, **size}, None

    def first(self, own):
        """The first round: plans own (from starts), the last winner, and draws around it."""
        s = self.size; own = own if self.keep is None else np.concatenate([own, self.keep[None]]); self.mean, self.std = own[-1], np.full((s["ahead"], 5), .3)
        self.best, self.value, self.told = None, np.inf, []; return np.concatenate([own, self.draw(s["plans"] - len(own))])

    def draw(self, n):
        return np.clip(self.mean + self.std * self.rng.standard_normal((n, *self.mean.shape)), 0, 1)

    def tell(self, plans, x):
        """Judge plans and move the search towards the best ones."""
        c = judged(self.cost, x)
        if self.best is None:
            self.stay = float(judged(self.cost, still(x))[0])
        o = np.argsort(c, kind="stable")[:self.size["best"]]; self.mean, self.std = plans[o].mean(0), np.maximum(plans[o].std(0), .03)
        if c[o[0]] < self.value:
            self.best, self.value, self.pick = plans[o[0]], float(c[o[0]]), {k: (v[o[0]].tolist() if v.ndim == 2 else float(v[o[0]])) for k, v in vars(x).items()}
        self.told.append(self.value)

    def done(self):
        """True if no plan is better than making no more pulls. Otherwise the winner is kept for the next search."""
        self.keep = np.concatenate([self.best[1:], self.best[-1:]]); return self.value >= self.stay


def choose(planners, m, r, h, end_r, end_h, info):
    """One decision for every pot of m at once. Returns the first pull of each winner (B, 5) and who makes no more pulls."""
    B, s = len(planners), planners[0].size; n = s["plans"]; rep = np.repeat(np.arange(B), n); own = starts(m, r, h, s["ahead"]); told = {k: v[rep] for k, v in info.items()}
    for t in range(s["rounds"]):
        plans = np.stack([p.first(own[i]) if t == 0 else p.draw(n) for i, p in enumerate(planners)])
        x = look(m.take(rep), plans.reshape(-1, *plans.shape[2:]), r[rep], h[rep], end_r[rep], end_h[rep], told)
        for i, p in enumerate(planners):
            p.tell(plans[i], SimpleNamespace(**{k: v[i * n:(i + 1) * n] for k, v in vars(x).items()}))
    stop = np.array([p.done() for p in planners]); return np.stack([p.best[0] for p in planners]), stop


def play(ways, m, cost, seeds, on=None, straight=None, **size):
    """Whole throws in the ring model, all pots together. ways: per pot its list of (radii m, height m). straight (B,): route a, whose steps all are the final shape and end within .15 cm of it.
    Returns per pot: ok, pulls, steps done, and one line per pull. The planner's own model is also the clay here, so this flatters it: only MuJoCo counts."""
    B = len(ways); ps = [Planner(cost, s, **size) for s in seeds]; step, n, ok, alive, lines = np.zeros(B, int), np.zeros(B, int), np.ones(B, bool), np.ones(B, bool), [[] for _ in range(B)]; straight = np.zeros(B, bool) if straight is None else straight
    end_r, end_h = np.array([w[-1][0] for w in ways]), np.array([w[-1][1] for w in ways]); total = np.array([len(w) for w in ways])
    while alive.any():
        k = np.flatnonzero(alive); x = m.take(k); r, h = np.array([ways[i][step[i]][0] for i in k]), np.array([ways[i][step[i]][1] for i in k])
        a, stop = choose([ps[i] for i in k], x, r, h, end_r[k], end_h[k], dict(pulls=n[k], step=step[k] + 1, steps=total[k], made=step[k] / total[k])); go = np.flatnonzero(~stop); near = np.zeros(len(k), bool)
        if len(go):
            y = x.take(go); ar, ah, pinch, low, move = ask(y, a[go], r[go], h[go]); risk, strange = y.pull(ar, ah, pinch, low); m.put(k[go], y); n[k[go]] += 1; e = outline_error(*y.outline(), r[go], h[go]); near[go] = e < TOL
            for j, i in enumerate(k[go]):
                lines[i].append(dict(step=int(step[i]) + 1, move_cm=round(100 * float(move[j]), 3), pinch=round(float(pinch[j]), 3), low=bool(low[j]), err=round(100 * float(e[j]), 3), risk=round(float(risk[j]), 2), strange=round(float(strange[j]), 3), value=round(ps[i].value, 4), stay=round(ps[i].stay, 4)))
            fell = k[go[risk > 0]]; ok[fell] = alive[fell] = False
        end = k[(stop | near | (n[k] >= PASSES)) & alive[k]]; step[end] += 1; n[end] = 0; out = step[end] >= total[end]; alive[end[out]] = False
        s = end[~out & straight[end]]
        if len(s):
            q = m.take(s); alive[s[outline_error(*q.outline(), end_r[s], end_h[s]) < TOL]] = False
        for i in end:
            ps[i].keep = None
    return ok, step, lines
