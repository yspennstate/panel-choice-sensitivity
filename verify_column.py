"""Cross-check the four price certificates with a pure-column formula.

No optimization over the simplex and no use of the active-set or row-transfer routines.
Data, feature construction and fitted logistic models are shared with replicate.py.
"""
from pathlib import Path
import sys,json,math
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
import numpy as np
from threadpoolctl import threadpool_limits
from replicate import verified,sample,matrix
def verify(X,V,B,w,rec):
    if rec['kind']!='bounded':raise ValueError('no tight interval')
    a=int(rec['support_max'])
    p=float(rec['price'])
    # At a pure baseline, each row has one donor and one recipient.
    d=V-X[:,a]
    z=np.minimum(V,np.maximum(X[:,a],d/p))
    m=np.divide(z-X[:,a],d,out=np.zeros_like(z),where=d>0)
    if np.any(m<0.) or np.any(m>1.):raise ArithmeticError('infeasible choice')
    gain=B-math.fsum(w*np.log(z))
    cost=math.fsum(w*m)
    # Evaluate expected excess by column, using one-dimensional arrays.
    h=[]
    for j in range(X.shape[1]):
        h.append(math.fsum(w*((X[:,j]-z+np.maximum(0.,V-X[:,j]-p*z))/z)))
    top=np.argsort(h)[-2:]
    if top[-1]!=a or h[a]-h[top[0]]<=1e-12:raise ArithmeticError('column not strictly supporting')
    lower=(gain-h[a])/p
    if abs(gain)>1e-11 or abs(cost-lower)>1e-11:raise ArithmeticError('price witness')
    # Separate, attained negative-gain forecast with unambiguous numerical margin.
    u=m+(1.-m)*(d>0)*1.e-7
    feasible_gain=B-math.fsum(w*np.log(X[:,a]+d*u))
    upper=math.fsum(w*u)
    if feasible_gain>=-1e-12 or not lower<=upper:raise ArithmeticError('upper bound')
    if abs(rec['lower']-lower)>1e-9 or abs(rec['upper']-cost)>1e-9:raise ArithmeticError('mismatch')
    return dict(column=a,price=p,break_even=cost,score_residual=gain,lower=lower,upper=upper,
        upper_gain=feasible_gain,runner_up=int(top[0]),support_separation=h[a]-h[top[0]],
        full=int((m==1).sum()),partial=int(((m>0)&(m<1)).sum()))
def run():
    folder=root.parent/'data'
    verified(folder)
    d=sample(folder,'NHANES3');e=sample(folder,'NHANES4')
    records=json.loads((root/'aggregate.json').read_text())['runs']
    out={}
    for rec in records:
        target=rec['training']
        X,t,_=matrix(d,e,target)
        V=X.max(axis=1)
        out[target]={}
        for name,L in rec['by_weight'].items():
            w=e.WTMEC2YR.to_numpy(float) if name=='exam' else np.ones(len(e))
            w=w/w.sum()
            level=math.fsum(w*t*e[target].to_numpy())
            res=verify(X,V,level,w,L)
            out[target][name]=res
            print(target,name,res,flush=True)
    (root/'check.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
