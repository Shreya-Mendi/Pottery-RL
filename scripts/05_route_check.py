"""Step 5: build all four routes for the middle throw of each form and mass, plus the shortest throw, and check the rules in src/wheel/routes.py hold.
Prints steps, step cap and biggest even step (cm), peak in-between own-weight stress over yield for b, c, d, and route c heights. About 2.5 minutes."""
import sys,time,numpy as np
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
from src.clay_profile import bench; from src.wheel import routes as R, stress as S
def go(g):
    t=time.time(); q=g.iloc[0]; real=[(q0.r_cm,q0.height_cm) for q0 in g.itertuples()]; cap=R.biggest_step(real)
    b=R.biggest_step([real[0]]+R.even(real[0],real[-1],len(real)-1))
    try: x=R.routes(g)
    except ValueError as e: return (q["shape"],q.clay_kg,len(real)-1,'cap',round(cap,2),'even',round(b,2),str(e))
    st=lambda w:max((R.own_weight(*y,q["shape"],q.clay_kg) for y in w[:-1]),default=0)
    c=[real[0]]+x['c']
    assert len(x['b'])==len(x['c'])==len(x['d'])==len(real)-1 and np.allclose(c[-1][0],real[-1][0]) and c[-1][1]==real[-1][1] and R.biggest_step(c)<=cap+1e-9
    return (q["shape"],q.clay_kg,len(real)-1,'cap',round(cap,2),'even',round(b,2),'peak b c d',*[round(st(x[k]),3) for k in 'bcd'],'h c',[round(float(y[1]),1) for y in c],round(time.time()-t))
d=bench.load('train').sort_values(['throw_id','step']); G=[]
for (s,k),h in d.groupby(['shape','clay_kg']):
    c=h.groupby('throw_id').n_steps.first().sort_values(kind='stable'); G.append(d[d.throw_id==c.index[len(c)//2]])
c=d.groupby('throw_id').n_steps.first(); G.append(d[d.throw_id==c.idxmin()])
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(go,G): print(*r,flush=True)
    # cheap feasibility over all throws: is the cap at least the even step?
    n=0;w=0
    for _,g in d.groupby('throw_id'):
        real=[(q.r_cm,q.height_cm) for q in g.itertuples()]; n+=1; w+=R.biggest_step(real)<R.biggest_step([real[0]]+R.even(real[0],real[-1],len(real)-1))
    print('throws',n,'cap below even step',w)
