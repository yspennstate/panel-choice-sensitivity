"""Bounds on the smallest average change of panel weights that erases a log-score gain.

The outcome, models, shifts, weights and observations are fixed. No sampling claims.
Do not write row-level output. Requires numpy and scipy.
"""
import numpy as np
from scipy.optimize import brentq, minimize

def problem(X,w,B):
    X,w=np.asarray(X,dtype=float), np.asarray(w,dtype=float)
    if (X.ndim!=2 or not X.size or w.shape!=(len(X),) or np.any(w<0) or
        not np.isfinite(w).all() or not np.isfinite(X).all() or
        np.any(X<=0) or abs(w.sum()-1)>1e-10 or not np.isfinite(B)):
        raise ValueError("bad panel matrix, weights or level")
    return X,w/w.sum(),float(B)

def tangent(X,V,w,z,lam,block=32):
    """All support functions, tiled so the active calculation uses O(n*block) workspace."""
    scores=np.empty(X.shape[1])
    for j in range(0,X.shape[1],block):
        a=X[:,j:j+block]/z[:,None]
        if lam is not None:np.maximum(a,(V/z-lam)[:,None],out=a)
        scores[j:j+block]=w@(a-1.)
    return scores

def rows(A,V,q,lam,order=None,need_grad=False):
    """Optimal transfer out of each supported donor at a fixed positive price."""
    if lam<=0 or not np.isfinite(lam):raise ValueError("price")
    if order is None:order=A.argsort(axis=1)
    z=A @ q
    mass=np.zeros(len(V))
    for j in order.T:
        d=V-A[np.arange(len(V)),j]
        add=np.maximum(0.,np.minimum(q[j],1./lam-np.divide(z,d,out=np.full(len(V),np.inf),where=d>0)))
        z+=d*add
        mass+=add
    g=np.maximum(A/z[:,None],(V/z-lam)[:,None])-1 if need_grad else None
    return z,mass,g

def restricted(A,V,w,lam,start):
    """For fixed price maximize the penalized log score over a small active simplex."""
    order=A.argsort(axis=1)
    def evalq(q):
        z,c,g=rows(A,V,q,lam,order,True)
        return -(w@(np.log(z)-lam*c))*1000, -(w @ g)*1000
    if len(start)==1:q=np.ones(1)
    else:
        r=minimize(evalq,start,jac=True,bounds=[(0.,1.)]*len(start),
                   constraints={'type':'eq','fun':lambda q:q.sum()-1,'jac':lambda q:np.ones_like(q)},
                   method='SLSQP',options={'ftol':1e-14,'maxiter':200})
        q=np.maximum(0.,r.x)
        if not np.isfinite(q).all() or q.sum()<=0:raise ArithmeticError("no simplex candidate")
        q/=q.sum()
    z,c,_=rows(A,V,q,lam,order)
    return q,z,c

def common(X,w,V):
    vals=np.array([w @ np.log(x) for x in X.T])
    j=int(vals.argmax())
    active=[j];q=np.ones(1)
    for _ in range(min(32,len(vals))):
        A=X[:,active]
        if len(active)>1:
            def obj(x):
                z=A @ x
                return -1000*w @ np.log(z),-1000*((w/z)@A-1)
            fit=minimize(obj,q,jac=True,bounds=[(0.,1.)]*len(q),
                    constraints={'type':'eq','fun':lambda x:x.sum()-1,'jac':lambda x:np.ones_like(x)},
                    method='SLSQP',options={'ftol':1e-14,'maxiter':300})
            q=np.maximum(fit.x,0.)
            q/=q.sum()
        z=A @ q;gap=tangent(X,V,w,z,None)
        k=int(gap.argmax())
        if gap[k]<=1e-11 or k in active:break
        active.append(k);q=np.r_[q,0.]
    return active,q,z,max(0.,float(gap.max()))

def break_even(X,w,B,tol=2e-9):
    """Return a feasible cost and a global lower bound, even if the optimizer stalls."""
    X,w,B=problem(X,w,B)
    V=X.max(axis=1)
    c0,q0,z0,eps0=common(X,w,V)
    g0=float(B-w @ np.log(z0))
    g1=float(B-w @ np.log(V))
    rec=dict(shared_gain=g0,shared_lower=g0-eps0,personal_gain=g1,common=c0)
    if g0<=0:return dict(rec,kind='already_nonpositive',lower=0.,upper=0.)
    if g1>0:return dict(rec,kind='no_reversal',lower=None,upper=None)
    if g1==0:
        cost=1.-float((w@(X==V)).max())
        return dict(rec,kind='boundary',lower=cost,upper=cost)
    active=c0.copy();q=q0.copy()
    bestlo=0.;besthi=1.;winner={}
    price_upper=float(np.max(V/X.min(1)-1))+1.
    for _ in range(24):
        A=X[:,active]
        warm=[q.copy()]
        def diff(price):
            qq,z,c=restricted(A,V,w,price,warm[0])
            warm[0]=qq
            return float(B-w @ np.log(z))
        tiny=1e-14
        lo=diff(tiny)
        hi=diff(price_upper)
        if lo>0 or hi<=0:break
        lam=brentq(diff,tiny,price_upper,xtol=1e-14,rtol=1e-14,maxiter=100)
        q,z,c=restricted(A,V,w,lam,warm[0])
        score=tangent(X,V,w,z,lam)
        j=int(score.argmax())
        g=float(B-w @ np.log(z));cost=float(w @ c)
        lower=float((g-score[j])/lam)
        # To pass equality by a small margin, mix with a row maximum.
        # Cost 1 at that endpoint is conservative. Concavity lower bounds the new log score.
        mix=0. if g < -1e-14 else min(1.,(g+1e-14)/max(g-g1,1e-30))
        upper=float(cost+(1.-cost)*mix)
        feasible=float(B-w @ np.log(z*(1.-mix)+mix*V))
        if feasible>1e-13:raise ArithmeticError('infeasible upper witness')
        bestlo=max(bestlo,lower)
        if upper<=besthi:
            besthi=upper
            winner=dict(anchor=active.copy(),weights=[float(v) for v in q],price=float(lam),residual=g,
                        attained_cost=cost,feasible_gain=feasible,fill=mix,full=int((c>=1.-1e-10).sum()),
                        part=int(((c>1e-10)&(c<1-1e-10)).sum()),support_max=j)
        if bestlo>besthi+1e-9:raise ArithmeticError('duality violation')
        if besthi-bestlo<tol or j in active:break
        active.append(j);q=np.r_[q,0.]
    return dict(rec,kind='bounded' if besthi-bestlo<tol else 'wide_interval',lower=bestlo,upper=besthi,**winner)

def classic(X,w,B):
    """Independent check of the two previously reported thresholds with a fixed anchor."""
    X,w,B=problem(X,w,B);V=X.max(axis=1)
    if X.shape[1]!=512 or len(w)!=16531:raise ValueError('not the historical matrix')
    r0=X[:,511]
    D=X/r0[:,None]-1
    derivative=float(np.max((w @ np.where(D>=0,D,D*(r0/V)[:,None]))[:511]))
    rec=dict(uniform_derivative=derivative)
    for r in [.512877,.512878]:
        z=(1.-r)*r0+r*V
        rec['r'+str(r)]=float(B-w @ np.log(z))
    a=X[:,493]
    for k in [1042,1043]:
        u=np.log(a);v=np.log(V)
        score=float(B-w @ u-np.sort(w*(v-u))[-k:].sum())
        best=[]
        for j in range(X.shape[1]):
            ref=u+(X[:,j]-a)/a
            best.append(float(B-w @ ref-np.sort(w*(v-ref))[-k:].sum()))
        rec['k'+str(k)]=dict(upper=score,lower=min(best),winner=int(np.argmin(best)))
    return rec
