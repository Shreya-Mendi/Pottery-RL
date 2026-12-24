"""Why did some single moves in 03_real_pots.json collapse? Run 03_real_pot_check.py first.

stand: the failed pots spin untouched for 2.5 s at 150 rpm (all firm failures, 14 of the soft ones).
move: the firm failures again with wheel and fingers at half speed, and six firm successes at a doubled timestep.
Writes data/outputs/03_collapse_check.json. About 20 minutes on 8 processes.
"""
import sys,time,json,os
from pathlib import Path
R=str(Path(__file__).resolve().parents[1]);sys.path.insert(0,R);os.chdir(R+'/data/outputs')
import numpy as np,mujoco
from concurrent.futures import ProcessPoolExecutor,as_completed
from src.clay_profile import bench
from src.wheel.pot import Pot,outline_error
from src.wheel.scene import Clay,build,tet_volumes
J=json.load(open(R+'/data/outputs/03_real_pots.json'))
mv=[x for x in J if x['kind']=='move']
def mk(i,ys,rpm=150,**k):
    q=bench.moves(bench.load('train')).iloc[i]
    return q,Pot(np.asarray(q.r_cm_from)/100,q.height_cm_from/100,q.clay_kg,Clay(yield_stress=ys,poisson=.4),n_theta=24,cell=.012,force=200,rpm=rpm,**k)
def stand(i,ys,rpm,T=2.5):
    q,p=mk(i,ys,rpm);me=p.mesh();r=p.outline()[0].max()
    m=build(p.clay,mesh=me,outer0=(r+.08,.05),inner0=(0,p.outline()[1]+.08),**p.sim)[0];d=mujoco.MjData(m)
    d.qvel[0]=d.ctrl[0]=p.om;mujoco.mj_forward(m,d);v0=tet_volumes(d.flexvert_xpos,me[1]);h0=d.flexvert_xpos[:,2].max();ok=True;nc=0
    for s in range(int(T/m.opt.timestep)):
        mujoco.mj_step(m,d);nc=max(nc,d.ncon)
        if s%25==0 and not(np.isfinite(d.qpos).all() and (tet_volumes(d.flexvert_xpos,me[1])/v0).min()>0): ok=False;break
    return dict(t='stand',row=i,ys=ys,rpm=rpm,ok=ok,sag_mm=round(1000*(h0-d.flexvert_xpos[:,2].max()),1),contacts=int(nc),rmax=round(100*r,1),h=round(100*h0,1),wall=round(1000*float((np.hypot(*p.W[0,1,2:,:2].T)-np.hypot(*p.W[0,0,2:,:2].T)).mean()),1))
def move(i,ys,rpm,speed,dt):
    q,p=mk(i,ys,rpm,dt=dt);ok,n=p.reshape(q.r_cm_to/100,q.height_cm_to/100,speed=speed);a,b=p.outline()
    return dict(t='move',row=i,ys=ys,rpm=rpm,speed=speed,dt=dt,ok=ok,err=round(outline_error(a*100,b*100,q.r_cm_to,q.height_cm_to),3),h=round(100*b,1),wob=round(100*p.wobble(),2),sim=round(p.sim_s,1),cpu=round(p.wall_s,1))
if __name__=='__main__':
    F=[x['row'] for x in mv if x['yield_pa']==2e4 and not x['ok']];G=[x['row'] for x in mv if x['yield_pa']==2e4 and x['ok']]
    job=[(stand,(i,2e4,150)) for i in F]+[(move,(i,2e4,75,.015,.002)) for i in F]
    job+=[(move,(i,2e4,150,.03,.004)) for i in G[:6]]
    job+=[(stand,(x['row'],1e4,150)) for x in mv if x['yield_pa']==1e4 and not x['ok']][:14]
    out=[];t=time.time()
    with ProcessPoolExecutor(8) as ex:
        for f in as_completed([ex.submit(g,*a) for g,a in job]):
            r=f.result();out.append(r);print(round(time.time()-t),r,flush=True);json.dump(out,open('03_collapse_check.json','w'),default=float)
