"""Step 7, the planner (src/wheel/plan.py). Its cost is in src/wheel/cost.py; the choices there are Shreya's.

Usage: python scripts/07_plan.py check [part]        tests of the machinery, about a minute a part (robot, planner, throws, money, mujoco). They use made-up costs that are not candidates for the real one, so nothing here is a result
       python scripts/07_plan.py dev [processes] [NAME=value ...] [script]     the 16 practice throws on all four routes in the ring model, with the cost (or with constants of it changed, or with the old script). For trying out costs; the cost is saved next to its numbers (07_state/dev_*)
       python scripts/07_plan.py mujoco <throw> <route> [NAME=value ...]    one throw in MuJoCo, planned in the ring model from the real pot before every pull. Every pull is saved, so stop and start freely
       python scripts/07_plan.py test [processes]    THE COMPARISON: step 5's 48 throws on all four routes in MuJoCo with the frozen cost. About 30 hours on 4 cores; stop and start freely. Says only how many are done
       python scripts/07_plan.py compare             its tables, once all 192 are done: the routes against each other as in step 5, and the planner against step 5's script
"""
import hashlib
import importlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.wheel import plan as L  # noqa: E402
from src.wheel import cost as C  # noqa: E402
from src.wheel.many import Many, outline_error, script  # noqa: E402
from src.wheel.ring_pot import RingPot  # noqa: E402

cost = C.cost
M = importlib.import_module("05_routes"); B, DATA = M.B, M.DATA; SAVE, OUT = DATA / "07_state", DATA / "07_plan.jsonl"; FROZEN = "b1272f"; JUDGES = ("French4", "Multani5", "Prajapati2")


def practice(n=2):
    """Practice throws: n of each kind of pot, by the nine potters the ring model was fitted on, none of the 48 of step 5 or the ten used to tune the script."""
    g = M.data().groupby("throw_id").first(); g = g[~g.index.isin(M.OLD + M.plan()) & ~g.potter.isin(JUDGES)]; rng = np.random.default_rng(7)
    return [int(i) for s in M.FORMS for kg in (.75, 2.25) for i in rng.choice(np.sort(g[(g["shape"] == s) & (g.clay_kg == kg)].index), n, replace=False)]


def ways(i):
    """Throw i: first outline and the four routes, in m."""
    M.SAVE = SAVE; d = M.data(); g = d[d.throw_id == i]; q = g.iloc[0]; m = lambda x: (np.asarray(x[0]) / 100, float(x[1]) / 100)
    return q, m((q.r_cm, q.height_cm)), {k: [m(x) for x in v] for k, v in M.targets(i, g).items()}


def pots(ids, routes):
    J = [(i, *ways(i), k) for i in ids for k in routes]; m = Many.from_outlines([f[0] for _, _, f, _, _ in J], [f[1] for _, _, f, _, _ in J], [q["shape"] for _, q, *_ in J], [q.clay_kg for _, q, *_ in J]); return J, m


def say(name, ok, note=""):
    print("pass" if ok else "FAIL", name, note, flush=True); return ok


def robot():
    """The batched robot against RingPot: one pull, then whole scripted throws."""
    B.Pot = RingPot; ids = practice(1); J, m = pots(ids, "d"); ok = []; one = []
    for (i, q, f, w, _), P in zip(J, m.P):
        p = B.pot(q.r_cm, q.height_cm, q["shape"], q.clay_kg, M.YS, True); one.append(p)
    ok.append(say("same pots to start from", max(abs(p.section() - P).max() for p, P in zip(one, m.P)) < 1e-7, f"largest difference {1000 * max(abs(p.section() - P).max() for p, P in zip(one, m.P)):.4f} mm"))
    r, h = np.array([w["d"][0][0] for *_, w, _ in J]), np.array([w["d"][0][1] for *_, w, _ in J]); a = m.take(np.arange(len(J))); risk, _ = a.pull(r, h, np.full(len(J), .9), np.arange(len(J)) % 2 == 0)
    for j, p in enumerate(one):
        p.trace(r[j], h[j], gap=.9, low=.004 if j % 2 == 0 else None); p.narrow_foot()
    gap = 1000 * max(np.abs(p.section() - P).max() for p, P in zip(one, a.P)); ok.append(say("same pull", gap < 1e-3 and np.abs(risk - [p.risk for p in one]).max() < 1e-3, f"largest difference {gap:.4f} mm, collapse score {np.abs(risk - [p.risk for p in one]).max():.4f}"))
    m = pots(ids, "d")[1]; alive, n = np.ones(len(J), bool), np.zeros(len(J), int); T = max(len(w["d"]) for *_, w, _ in J)
    for t in range(T):
        k = np.array([j for j in range(len(J)) if alive[j] and t < len(J[j][3]["d"])])
        if len(k):
            x = m.take(k); good, c = script(x, np.array([J[j][3]["d"][t][0] for j in k]), np.array([J[j][3]["d"][t][1] for j in k])); m.put(k, x); n[k] += c; alive[k[~good]] = False
    e = outline_error(*m.outline(), np.array([w["d"][-1][0] for *_, w, _ in J]), np.array([w["d"][-1][1] for *_, w, _ in J])) * 100; rows = []
    for i, q, f, w, _ in J:
        p = B.pot(q.r_cm, q.height_cm, q["shape"], q.clay_kg, M.YS, True); good, c = True, 0
        for r1, h1 in w["d"]:
            good, k = p.pull(r1, h1, B.PASSES, gap=B.GAP, **B.PULL); c += k
            if not good:
                break
        rows.append((good, c, B.err(p, 100 * w["d"][-1][0], 100 * w["d"][-1][1])))
    print("  whole throws, RingPot | batched: held, pulls, cm", [(a, b, c, bool(x), int(y), round(float(z), 3)) for (a, b, c), x, y, z in zip(rows, alive, n, e)])
    ok.append(say("whole scripted throws, all held or fallen alike", all(a == x for (a, *_), x in zip(rows, alive)))); ok.append(say("same pulls and end error", all(b == y for (_, b, _), y in zip(rows, n)) and max(abs(c - z) for (*_, c), z in zip(rows, e)) < .002, f"largest {max(abs(c - z) for (*_, c), z in zip(rows, e)):.3f}")); return all(ok)


CLOSE, STAND, NOTHING = lambda x: x.err[:, -1], lambda x: -x.stands[:, -1], lambda x: x.pulls[:, -1]      # made-up costs: only closeness, only not falling, only few pulls


def planner():
    ids = practice(1); J, m = pots(ids, "d"); B_ = len(J); ok = []; g = lambda n: np.array([w["d"][0][n] if n else w["d"][0][0] for *_, w, _ in J]); r, h = g(0), g(1); end = np.array([w["d"][-1][0] for *_, w, _ in J]), np.array([w["d"][-1][1] for *_, w, _ in J])
    info = dict(pulls=np.zeros(B_, int), step=np.ones(B_, int), steps=np.array([len(w["d"]) for *_, w, _ in J]), made=np.zeros(B_)); t = time.time(); ps = [L.Planner(CLOSE, i) for i in ids]; a, stop = L.choose(ps, m.take(np.arange(B_)), r, h, *end, info); took = time.time() - t
    v = np.array([p.told for p in ps]); base = L.look(m.take(np.repeat(np.arange(B_), 3)), L.starts(m, r, h, 3).reshape(-1, 3, 5), np.repeat(r, 3, 0), np.repeat(h, 3), np.repeat(end[0], 3, 0), np.repeat(end[1], 3), {k: np.repeat(x, 3) for k, x in info.items()}).err[:, -1].reshape(-1, 3).min(1)
    ok.append(say("never worse than the script's own pulls", (v[:, -1] <= base + 1e-9).all(), f"cm after 3 pulls, script {np.round(base, 3)}, planner {np.round(v[:, -1], 3)}")); ok.append(say("each round at least as good as the one before", (np.diff(v, axis=1) <= 0).all() and (v[:, -1] < v[:, 0]).mean() > .7, f"mean per round {np.round(v.mean(0), 3)}"))
    rng = np.random.default_rng(1); n = 3 * L.SIZE["plans"]; R = rng.random((B_ * n, 3, 5)); k = np.repeat(np.arange(B_), n); rand = L.look(m.take(k), R, r[k], h[k], end[0][k], end[1][k], {q: x[k] for q, x in info.items()}).err[:, -1].reshape(B_, n).min(1)
    ok.append(say("better than as many random plans", v[:, -1].mean() < rand.mean(), f"random {rand.mean():.3f}, planner {v[:, -1].mean():.3f}; {took / B_:.2f} s a decision"))
    b, stop2 = L.choose([L.Planner(CLOSE, i) for i in ids], m.take(np.arange(B_)), r, h, *end, info); ok.append(say("same seed, same choice", np.array_equal(a, b)))
    for name, c in (("only not falling", STAND), ("only few pulls", NOTHING)):
        ok.append(say(f"a cost of {name} makes no pulls", L.choose([L.Planner(c, i) for i in ids], m.take(np.arange(B_)), r, h, *end, info)[1].all()))
    A = rng.random((B_ * 200, 5)); k = np.repeat(np.arange(B_), 200); x = m.take(k); ar, ah, pinch, low, move = L.ask(x, A, r[k], h[k]); r0, h0 = x.outline(); up = (ah - h0) / h0
    ok.append(say("pulls stay in range", move.max() <= .016 + 1e-9 and pinch.min() >= .75 and pinch.max() <= 1.05 and up.max() <= .5 + 1e-9 and up.min() >= -.05 - 1e-9, f"radius to {100 * move.max():.2f} cm, pinch {pinch.min():.2f}-{pinch.max():.2f}, height {up.min():+.2f} to {up.max():+.2f}")); return all(ok)


def throws():
    """Whole throws with a small planner and the made-up cost of only closeness: do they run through, and are the limits kept?"""
    ids = practice(1)[::2]; J, m = pots(ids, "ad"); small = dict(plans=16, ahead=2, rounds=2, best=4); W = [w[k] for *_, w, k in J]; a = np.array([k == "a" for *_, k in J]); start = m.take(np.arange(len(J))); ok, step, lines = L.play(W, m, CLOSE, range(len(J)), straight=a, **small); good = []
    per = [max([sum(x["step"] == s for x in l) for s in {x["step"] for x in l}], default=0) for l in lines]; e = 100 * outline_error(*m.outline(), np.array([w[-1][0] for w in W]), np.array([w[-1][1] for w in W])); before = 100 * outline_error(*start.outline(), np.array([w[-1][0] for w in W]), np.array([w[-1][1] for w in W]))
    good.append(say("every throw ends by finishing, falling or (straight) arriving", all(not o or s == len(w) or (k and x < 100 * L.TOL) for o, s, w, k, x in zip(ok, step, W, a, e)))); good.append(say("at most 60 pulls a step", max(per) <= L.PASSES, f"most {max(per)}, pulls a throw {[len(l) for l in lines]}"))
    good.append(say("pots that hold end closer than they began", (e[ok] < before[ok]).all(), f"{ok.sum()} of {len(ok)} held")); m2 = start.take(np.arange(len(J))); o2, s2, l2 = L.play(W, m2, CLOSE, range(len(J)), straight=a, **small); good.append(say("the same again gives the same", l2 == lines and np.array_equal(m.P, m2.P))); return all(good)


def money():
    """The cost itself, by hand: closer is better, a likely fall costs FALL times its chance, every pull costs PULL, and broken costs are refused."""
    from types import SimpleNamespace as X
    x = X(err=np.array([[1, .9], [1, .9], [1, 1.0]]), stands=np.array([[1, 1], [1, .96], [1, 1.0]]), pulls=np.array([[4, 7], [4, 7], [4, 4]])); want = np.array([.9 + 3 * C.PULL, .9 + .04 * C.FALL + 3 * C.PULL, 1.0]); got = cost(x); ok = [say("the cost by hand", np.allclose(got, want), f"with a fall worth {C.FALL:g} cm and a pull {C.PULL:g} cm: {np.round(got, 3)}")]
    ids = practice(1)[:1]; J, m = pots(ids, "d"); w = J[0][3]["d"]
    for bad in (lambda x: x.err, lambda x: x.err[:, 0] * np.nan):
        try:
            L.play([w], m.take([0]), bad, [0]); ok.append(say("a broken cost is refused", False))
        except ValueError as e:
            ok.append(say("a broken cost is refused", True, f'"{e}"'))
    return all(ok)


def real(i, route, c, seed=0, most=None, tag=""):
    """Throw i on one route in MuJoCo. Before every pull the planner looks at the real pot, averaged around the wheel, and plans in the ring model. most: stop after this many pulls (tests)."""
    q, first, W = ways(i); way = W[route]; B.Pot = M.Saved; M.Saved.file = SAVE / f"{i}_{route}_{seed}{tag and '_' + tag if c is cost else '_test'}.pkl"; M.Saved.book = pickle.loads(M.Saved.file.read_bytes()) if M.Saved.file.exists() else []
    p = B.pot(q.r_cm, q.height_cm, q["shape"], q.clay_kg, M.YS, True); p.lines = []; t = L.Planner(c, 1000 * seed + i); end = np.array(way[-1][0])[None], np.array([way[-1][1]]); ok, log, picks, goal = True, [], [], way[-1]; gap = lambda r, h: 100 * float(outline_error(*[np.asarray(x)[None] for x in p.outline()], np.asarray(r)[None], np.array([h]))[0])
    for s, (r, h) in enumerate(way):
        if route == "a" and s and gap(*goal) < M.NEAR:
            break
        r, h, n, p.goal, t.keep = np.asarray(r)[None], np.array([h]), 0, s + 1, None
        while n < L.PASSES and (most is None or len(picks) < most):
            m = Many.from_pot(p, q["shape"], q.clay_kg); a, stop = L.choose([t], m, r, h, *end, dict(pulls=np.array([n]), step=np.array([s + 1]), steps=np.array([len(way)]), made=np.array([s / len(way)])))
            if stop[0]:
                break
            ar, ah, pinch, low, move = L.ask(m, a, r, h); ok = p.trace(ar[0], ah[0], gap=float(pinch[0]), low=L.LOW if low[0] else None); n += 1; picks.append(dict(pinch=round(float(pinch[0]), 3), move_cm=round(100 * float(move[0]), 3), expected=t.pick))
            if p.lines[-1]["aim_h"] != round(100 * float(ah[0]), 2):
                raise RuntimeError(f"{M.Saved.file.name}: the saved pulls were planned differently (another cost?). Move the file away to start again")
            if not ok:
                break
            p.narrow_foot(); picks[-1]["got"] = round(gap(r[0], h[0]), 3)
            if picks[-1]["got"] < 100 * L.TOL:
                break
        log.append(dict(move=s + 1, ok=bool(ok), pulls=n, h_to=round(100 * float(h[0]), 1), h_got=round(100 * float(p.outline()[1]), 1), err=B.err(p, 100 * r[0], 100 * h[0])))
        if not ok:
            break
    s = B.state(p); return dict(throw_id=int(i), route=route, seed=seed, potter=q.potter, community=q.community, shape=q["shape"], kg=float(q.clay_kg), ok=bool(ok), moves_done=len(log) - (not ok), moves=len(way), pulls=len(picks), h_from=round(100 * first[1], 1), h_to=round(100 * float(goal[1]), 1),
                                h_got=s["h_got"], err_after=B.err(p, 100 * np.asarray(goal[0]), 100 * goal[1]), r_got=s["r_got"], cpu_s=s["cpu_s"], log=log, fmax=max((x["fmax"] for x in p.lines), default=0), wobble_max=max((x["wobble"] or 0 for x in p.lines), default=0), each=[{**x, **y} for x, y in zip(p.lines, picks)])


def mujoco():
    """Three planned pulls in MuJoCo on a small pot, made twice: the second time from the saved file."""
    i = practice(1)[0]; f = SAVE / f"{i}_d_0_test.pkl"; f.unlink(missing_ok=True); ok = []; t = time.time(); a = real(i, "d", CLOSE, most=3); t1 = time.time() - t; t = time.time(); b = real(i, "d", CLOSE, most=3); t2 = time.time() - t
    ok.append(say("planned pulls run in MuJoCo", a["pulls"] == 3 or not a["ok"], f"throw {i}: {a['pulls']} pulls, held {a['ok']}, {t1:.0f} s")); ok.append(say("a restart repeats them from the saved file", a == b and t2 < t1, f"{t2:.0f} s"))
    print("  cm off after each pull, expected by the ring model | in MuJoCo:", [(round(x["expected"]["err"][1], 3), x.get("got")) for x in a["each"]]); f.unlink(missing_ok=True)
    x = real(i, "d", NOTHING); f.unlink(missing_ok=True); ok.append(say("a throw without a single pull is written down too", x["pulls"] == 0 and x["ok"] and x["each"] == [] and x["h_got"] > 0)); return all(ok)


def setting(words):
    """NAME=value words change constants of cost.py. Returns the changes and a name for this cost: a hash of cost.py plus the changes."""
    change = {k: float(v) for k, v in (x.split("=") for x in words if "=" in x)}
    if not all(hasattr(C, k) for k in change):
        sys.exit(f"cost.py has no constant called one of {list(change)}")
    return change, hashlib.sha256((ROOT / "src/wheel/cost.py").read_bytes()).hexdigest()[:6] + "".join(f"_{k}{v:g}" for k, v in sorted(change.items()))


def scripted(J, m):
    """The old script instead of the planner, same throws, same model."""
    ok, step, n = np.ones(len(J), bool), np.zeros(len(J), int), np.zeros(len(J), int)
    for t in range(max(len(w[k]) for *_, w, k in J)):
        q = np.array([j for j, (*_, w, k) in enumerate(J) if ok[j] and t < len(w[k]) and not (k == "a" and t and outline_error(*m.take([j]).outline(), w[k][-1][0][None], np.array([w[k][-1][1]]))[0] < L.TOL)], int)
        if len(q):
            x = m.take(q); good, c = script(x, *[np.array([J[j][3][J[j][4]][t][v] for j in q]) for v in (0, 1)]); m.put(q, x); n[q] += c; ok[q[~good]] = False; step[q[good]] += 1
    return ok, step, [[None] * c for c in n]


def one(a):
    """Practice throws a = (throw ids, seed, constants of cost.py to change, or "script") on all four routes in the ring model."""
    ids, seed, change = a; J, m = pots(ids, "abcd")
    if change != "script":
        vars(C).update(change)
    ok, step, lines = scripted(J, m) if change == "script" else L.play([w[k] for *_, w, k in J], m, cost, [1000 * seed + i for i, *_ in J], straight=np.array([k == "a" for *_, k in J])); e = outline_error(*m.outline(), np.array([w[k][-1][0] for *_, w, k in J]), np.array([w[k][-1][1] for *_, w, k in J]))
    return [dict(throw_id=i, route=k, potter=q.potter, shape=q["shape"], kg=float(q.clay_kg), ok=bool(o), err_after=round(100 * float(x), 3), h_got=round(100 * float(h), 1), h_to=round(100 * w[k][-1][1], 1), pulls=len(l), moves_done=int(s), moves=len(w[k]), cpu_s=0, each=l) for (i, q, _, w, k), o, s, l, x, h in zip(J, ok, step, lines, e, m.outline()[1])]


def tested(j):
    return real(*j, cost, tag=FROZEN)


def test(n):
    if setting([])[1] != FROZEN:
        sys.exit("cost.py is not the frozen one: the test throws are made with one cost only")
    ids = M.plan(); done = {(r["throw_id"], r["route"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set(); jobs = [(i, r) for i in ids for r in "dbca" if (i, r) not in done]; t = time.time()
    with ProcessPoolExecutor(n, max_tasks_per_child=1) as ex:
        list(ex.map(ways, ids))
        k, runs, bad = len(done), {ex.submit(tested, j): j for j in jobs}, []
        for f in as_completed(runs):
            if f.exception():                              # one broken run must not stop the others from being written down
                bad.append(runs[f]); print(f"FAILED {runs[f]}: {f.exception()!r}", flush=True); continue
            with OUT.open("a") as o:
                o.write(json.dumps(f.result()) + "\n")
            k += 1; print(f"{k} of {4 * len(ids)} runs, {time.time() - t:.0f} s", flush=True)
    if bad:
        sys.exit(f"{len(bad)} runs failed and are not written down: {bad}")


def compare(f=OUT):
    """Step 5's own tables on the planner's runs, then planner minus script on the same throws and routes."""
    a, b = M.read(f), M.read(M.OUT); need = 4 * len(M.plan())
    if len(a) != need:
        sys.exit(f"{len(a)} of {need} runs done: no table before all are, so that nobody stops or changes anything on a half result")
    M.show(f); t = M.pd.read_csv(DATA / "04_tolerance.csv").rename(columns=dict(clay_kg="kg")); a, b = (x.merge(t[["potter", "shape", "kg", "tolerance_cm"]], how="left").set_index(["throw_id", "route"]).sort_index() for x in (a, b)); b = b.loc[a.index]
    good = lambda x: (x.ok & (x.err_after <= x.tolerance_cm)).astype(float); fell = lambda x: (~x.ok).astype(float); print("\nplanner minus step 5's script, same throws, points")
    for name, g in (("success", good), ("collapse", fell)):
        y = g(a) - g(b)
        for r in ("d", "b", "c", "a", "all"):
            z = y.groupby("throw_id").mean() if r == "all" else y.xs(r, level="route"); m, lo, hi, n = M.boot(z, a.potter.groupby("throw_id").first().loc[z.index]); print(f"  {name:8s} {r:3s} {100 * m:+4.0f} ({100 * lo:+.0f} to {100 * hi:+.0f})" + ("  <- interval leaves out 0" if lo > 0 or hi < 0 else ""))
    print("\nheld pots, largest wobble mm and finger force, medians: planner | script")
    for r in "dbca":
        p, q = (x[x.ok].xs(r, level="route") for x in (a, b)); print(f"  {r}  {p.wobble_max.median():.1f} {p.fmax.median():.0f} | {q.wobble_max.median():.1f} {q.fmax.median():.0f}")


if __name__ == "__main__":
    mode = sys.argv[1]; SAVE.mkdir(exist_ok=True); t = time.time()
    if mode == "check":
        parts = dict(robot=robot, planner=planner, throws=throws, money=money, mujoco=mujoco); todo = sys.argv[2:] or list(parts); good = [parts[k]() for k in todo]; print("all passed" if all(good) else "SOMETHING FAILED", f"{time.time() - t:.0f} s"); sys.exit(not all(good))
    if mode == "dev":
        ids = practice(); n = int(next((x for x in sys.argv[2:] if x.isdigit()), 4)); change, tag = ("script", "script") if "script" in sys.argv else setting(sys.argv[2:]); text = (ROOT / "src/wheel/cost.py").read_text()
        with ProcessPoolExecutor(n) as ex:
            list(ex.map(ways, ids)); R = [r for x in ex.map(one, [(ids[j::2 * n], 0, change) for j in range(2 * n)]) for r in x]
        f = SAVE / f"dev_{tag}.jsonl"; f.with_suffix(".py").write_text(text); f.write_text("".join(json.dumps(r) + "\n" for r in R)); M.show(f); d = M.read(f); print(f"ALL FOUR ROUTES TOGETHER: held {d.ok.mean():.0%}, median error of held {d.err_after[d.ok].median():.3f} cm, inside .36 cm {(d.ok & (d.err_after <= .36)).mean():.0%}, pulls a throw {d.pulls.mean():.0f}"); print(f"{time.time() - t:.0f} s, cost {tag} ({f.name}). Practice throws, and the ring model is both the planner's head and the clay: for choosing a cost, not a result")
    if mode == "test":
        test(int(sys.argv[2]) if sys.argv[2:] else 4)
    if mode == "compare":
        compare()
    if mode == "mujoco":
        change, tag = setting(sys.argv[4:]); vars(C).update(change); r = real(int(sys.argv[2]), sys.argv[3], cost, tag=tag); f = SAVE / f"mujoco_{tag}.jsonl"; old = [x for x in map(json.loads, f.read_text().splitlines())] if f.exists() else []
        if not any((x["throw_id"], x["route"]) == (r["throw_id"], r["route"]) for x in old):
            with f.open("a") as o:
                o.write(json.dumps(r) + "\n")
        print({k: v for k, v in r.items() if k not in ("each", "r_got", "log")}, f"{time.time() - t:.0f} s")
