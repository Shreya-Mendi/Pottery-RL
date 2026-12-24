"""Which change made pots collapse: stiffer fingers or a tighter pinch? Six training moves, all four combinations, at most 4 pulls.

About 17 minutes on 8 processes. Writes data/outputs/03c_fingers.json.
"""
import json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from src.clay_profile import bench
from src.wheel.pot import Pot,outline_error
from src.wheel import stress as S
from src.wheel.scene import Clay
os.chdir(ROOT/'data/outputs')
def go(a):
    i,kp,gp=a;q=bench.moves(bench.load('train')).iloc[i];w=S.WALL[q['shape'],q.clay_kg]
    p=Pot(q.r_cm_from/100,q.height_cm_from/100,q.clay_kg,Clay(yield_stress=18e3,young=3e6,poisson=.3,density=1950),n_theta=24,cell=.012,force=200,kp=kp,slow_from=.06,floor=w[0]/1e3,profile=np.array(w[1:])/1e3)
    ok,k=p.pull(q.r_cm_to/100,q.height_cm_to/100,passes=4,gap=gp,stall=-1);r,h=p.outline()
    return dict(move=i,finger_stiffness=kp,gap=gp,ok=ok,pulls=k,err_cm=round(outline_error(100*r,100*h,q.r_cm_to,q.height_cm_to),3),fmax_n=round(p.fmax),wobble_mm=round(1000*p.wobble(),1))
if __name__=='__main__':
    t=time.time()
    with ProcessPoolExecutor(8) as ex:
        f=[ex.submit(go,(i,k,g)) for i in (2145,3025,318,2008,295,2209) for k,g in ((2e4,1.),(2e4,.9),(1e5,1.),(1e5,.9))]
        R=[]
        for x in as_completed(f): R.append(x.result());print(f'{time.time()-t:.0f}s',R[-1],flush=True)
    R.sort(key=lambda r:(r['move'],r['finger_stiffness'],r['gap']));Path('03c_fingers.json').write_text(json.dumps(R,indent=1))
