"""Regression tests and independent constrained-solver comparisons on small, synthetic inputs."""
import sys
from pathlib import Path
folder=Path(__file__).resolve().parent
sys.path[:0]=[str(folder),str(folder.parent/'deps')]
import numpy as np
from scipy.optimize import minimize
from tv import break_even,problem,rows,common

def primal(X,w,B):
    """Independent dense optimization with explicit absolute value epigraph."""
    n,m=X.shape
    def unpack(u):
        a=u[:m];p=u[m:m+n*m].reshape(n,m);d=u[m+n*m:].reshape(n,m)
        return a,p,d
    def cost(u):
        return .5*w @ unpack(u)[2].sum(axis=1)
    def eq(u):
        a,p,d=unpack(u)
        return np.r_[a.sum()-1,p.sum(axis=1)-1]
    def ineq(u):
        a,p,d=unpack(u)
        return np.r_[(d-p+a).ravel(),(d+p-a).ravel(),w @ np.log((X*p).sum(axis=1))-B]
    init=np.eye(m)[X.argmax(axis=1)]
    u0=np.r_[np.full(m,1/m),init.ravel(),np.abs(init-1/m).ravel()]
    fit=minimize(cost,u0,method='SLSQP',bounds=[(0.,1.)]*len(u0),constraints=[
        dict(type='eq',fun=eq),dict(type='ineq',fun=ineq)],options={'ftol':1e-12,'maxiter':600})
    if np.min(ineq(fit.x))< -1e-8 or np.abs(eq(fit.x)).max()>1e-8:
        raise ArithmeticError('dense solver failed')
    return fit.fun
def run():
    X=np.array([[2.,1.],[1.,2.]])
    w=np.ones(2)/2
    for k in range(1,11):
        h=1.5+k/25
        r=break_even(X,w,np.log(h))
        print('exact toy',h,r['lower'],r['upper'],flush=True)
        assert abs(r['upper']-(h-1.5))<1e-7 and r['upper']-r['lower']<1e-7
    assert break_even(X,w,np.log(1.4))['upper']==0
    assert break_even(X,w,np.log(2))['lower']==.5
    assert break_even(X,w,np.log(2.1))['kind']=='no_reversal'
    for bad in [-1.,np.nan,0.]:
        try:break_even([[1,bad]],[1],0.)
        except ValueError:pass
        else:raise AssertionError('invalid input')
    rng=np.random.default_rng(12029)
    errs=[];gaps=[];ntried=0
    for j in range(24):
        A=np.exp(rng.normal(0,.26,[3+j%3,2+j%3]));v=A.max(1)
        weights=rng.dirichlet(np.ones(len(A)))
        _,_,z,_=common(A,weights,v)
        low=weights @ np.log(z);high=weights @ np.log(v)
        if high-low<1e-6:continue
        B=low+(high-low)*rng.uniform(.12,.92)
        r=break_even(A,weights,B)
        u=primal(A,weights,B)
        assert r['lower']<=u+2e-7 and u<=r['upper']+2e-7,(r,u)
        err=abs(r['upper']-u)
        if err>1e-7:print('gap',j,r,u)
        ntried+=1
        errs.append(err);gaps.append(r['upper']-r['lower'])
    print('independent dense checks',ntried,'max cost difference',max(errs),'widest interval',max(gaps))
    assert ntried>=15 and max(errs)<1e-6
if __name__=='__main__':run()
