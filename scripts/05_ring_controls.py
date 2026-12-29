"""Step 5, ring model only, the same 48 throws: do the routes differ through the potters' shapes, their pacing, or the script's stop rule? A lead to test in MuJoCo, not a result.
Route e: straight-line shapes paced like the potter's. patient: the script gives up later. polish: every route goes on at the final shape, up to 150 pulls. Takes about 10 minutes next to other runs.
Usage: python scripts/05_ring_controls.py        writes data/outputs/05_ring_controls.json"""
import sys,importlib; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
M=importlib.import_module('05_routes'); B=M.B; from src.wheel.ring_pot import RingPot
T=pd.read_csv(ROOT/'data/outputs/04_tolerance.csv').set_index(['potter','shape','clay_kg']).tolerance_cm
def paced(first,way):
    """straight-line shapes, but each as far along as the potter's own step was (projection on the straight line, never going back)."""
    v=lambda x:np.r_[np.asarray(x[0]),x[1]*np.ones(len(x[0]))/1.0]; a,b=v(first),v(way[-1]); f=[float(np.clip((v(x)-a)@(b-a)/((b-a)@(b-a)),0,1)) for x in way]; f=np.maximum.accumulate(f); f[-1]=1
    return [(first[0]+q*(way[-1][0]-first[0]),first[1]+q*(way[-1][1]-first[1])) for q in f],f
def go(a):
    i,route,kind=a; d=M.data(); g=d[d.throw_id==i]; q=g.iloc[0]; W=M.targets(i,g); first=(np.asarray(q.r_cm),float(q.height_cm))
    way=paced(first,W['d'])[0] if route=='e' else W[route]
    goal=way[-1]; B.Pot=RingPot; p=B.pot(q.r_cm,q.height_cm,q['shape'],q.clay_kg,18e3,True); ok=True; n=0; pull=dict(B.PULL)
    if kind=='patient': pull.update(stall=1e-4,climb=2e-4)
    if kind=='polish': way=list(way)+[goal]*30           # every route: go on at the final shape until 150 pulls or no gain
    for k,(r,h) in enumerate(way):
        extra=kind=='polish' and k>=len(way)-30
        if (route=='a' or extra) and k and B.err(p,*goal)<.15: break
        if n>=150 and kind=='polish': break
        ok,m=p.pull(np.asarray(r)/100,h/100,B.PASSES,gap=B.GAP,**pull); n+=m
        if not ok: break
    e=B.err(p,*goal); hh=100*p.outline()[1]/goal[1]; return dict(i=i,route=route,kind=kind,potter=q.potter,ok=bool(ok),err=e,h=hh,n=n,good=bool(ok and e<=T[q.potter,q['shape'],q.clay_kg]))
if __name__=='__main__':
    ids=M.plan(); J=[(i,r,k) for k in ('as is','patient','polish') for r in 'abcde' for i in ids]
    with ProcessPoolExecutor(3) as ex: R=pd.DataFrame(ex.map(go,J,chunksize=4))
    R.to_json(ROOT/'data/outputs/05_ring_controls.json',orient='records')
    for (k,r),x in R.groupby(['kind','route'],sort=False):
        y=x[x.ok]; print(f"{k:8s} {r} fell {1-x.ok.mean():.0%} good {x.good.mean():.0%} good&height {(x.good&((x.h-1).abs()<=.1)).mean():.0%} err {y.err.median():.3f} h {y.h.median():.2f} pulls {x.n.mean():.0f}")
