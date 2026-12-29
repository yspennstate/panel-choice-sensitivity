"""Reproduce the aggregate panel comparison from public-use files."""
from pathlib import Path
import sys,os,warnings,hashlib,json,csv,math,argparse,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,rdata,scipy
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from tv import break_even,classic
LABS='albumin_gL creat_umol glucose_mmol lncrp lymph mcv rdw alp wbc'.split()
FIELDS=['age','age2','gender']+LABS
def verified(folder):
    with (ROOT/'sources.csv').open(encoding='utf-8-sig') as f:recs=list(csv.DictReader(f))
    if len(recs)!=10:raise ValueError('incomplete sources')
    for r in recs:
        if hashlib.sha256((folder/r['file']).read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError('bad digest '+r['file'])
def sample(folder,n):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Missing constructor for R class.*')
        f=rdata.read_rda(folder/(n+'.rda'))[n].copy()
    if not f.sampleID.is_unique:raise ValueError('duplicate')
    if n=='NHANES4':
        f=f[f.year.isin([2003,2005,2007,2009])].copy()
        dd=[]
        for k,year in zip('CDEF',[2003,2005,2007,2009]):
            a=pd.read_sas(folder/f'DEMO_{k}.xpt.gz',format='xport')
            a.index=str(year)+'_'+a.SEQN.astype(int).astype(str)
            dd.append(a[['WTMEC2YR','SDMVSTRA','SDMVPSU','RIAGENDR','RIDAGEYR']])
        f=f.join(pd.concat(dd),on='sampleID',validate='1:1')
        if not (f.gender.eq(f.RIAGENDR)&f.age.eq(f.RIDAGEYR)&f.WTMEC2YR.notna()).all():raise ValueError('design link')
        f=f[f.WTMEC2YR>0].copy()
    else:f['WTMEC2YR']=1.
    f['age2']=(f.age-50)**2
    keep=(f.eligstat.eq(1)&f.age.between(20,79)&f.health.isin(range(1,6))&
          f.time.notna()&f.status.notna()&np.isfinite(f[FIELDS].to_numpy(float)).all(axis=1))
    d=f.loc[keep].copy().reset_index(drop=True)
    known=d.status.eq(1)|d.ucod_leading.notna()
    if (d.time.lt(96)&~known).any():raise ValueError('missing endpoint')
    d['composite']=(known&d.time.le(96)).astype(int)
    d['restricted']=(d.status.eq(1)&d.time.le(96)).astype(int)
    return d

def ridge(A,y):
    # Separate implementation using a trust region and a polished normal equation.
    penalty=np.ones(A.shape[1]);penalty[0]=0
    def f(x):
        l=A @ x
        return np.logaddexp(0,(1-2*y)*l).sum()+.5*(x[1:]@x[1:])
    def jac(x):return A.T@(expit(A @ x)-y)+x*penalty
    def hess(x):return (A.T*(expit(A @ x)*expit(-A @ x)))@A+np.diag(penalty)
    init=np.zeros(A.shape[1]);init[0]=np.log(y.mean()/(1-y.mean()))
    opt=minimize(f,init,jac=jac,hess=hess,method='trust-exact',options={'gtol':1.e-6,'maxiter':60})
    x=opt.x.copy()
    for k in range(5):
        g=jac(x)
        if np.linalg.norm(g,np.inf)<1.e-9:break
        x-=np.linalg.solve(hess(x),g)
    error=np.linalg.norm(jac(x),np.inf)
    if not np.isfinite(error) or error>1.e-8:raise ArithmeticError('bad logistic residual')
    return x,float(error)

def matrix(d,e,train):
    u=d[FIELDS].to_numpy(float);v=e[FIELDS].to_numpy(float)
    m=u.mean(axis=0);sd=u.std(axis=0)
    A=np.column_stack((np.ones(len(d)),(u-m)/sd))
    C=np.column_stack((np.ones(len(e)),(v-m)/sd))
    y=d[train].to_numpy(float)
    t=.10*(e.health.to_numpy(float)-3)
    X=np.empty((len(e),512));err=[]
    for j in range(512):
        indices=[0,1,2,3]+[4+k for k in range(9) if (j>>k)&1]
        x,r=ridge(np.ascontiguousarray(A[:,indices]),y)
        eta=C[:,indices]@x
        X[:,j]=np.exp(np.logaddexp(0,eta+t)-np.logaddexp(0,eta))
        err.append(r)
    return X,t,max(err)

def analyze(d,e,train):
    X,t,r=matrix(d,e,train)
    rec=dict(training=train,n_train=len(d),n_test=len(e),train_events=int(d[train].sum()),
             test_events=int(e[train].sum()),max_score_residual=r,by_weight={})
    target=e[train].to_numpy(float)
    for name,w in [('equal',np.ones(len(e))),('exam',e.WTMEC2YR.to_numpy(float))]:
        w=w/w.sum()
        level=float(w@(t*target))
        t0=time.monotonic()
        stat=break_even(X,w,level)
        stat['fixed_wins']=int(np.sum(w @ np.log(X)<level))
        rec['by_weight'][name]=stat
        print(train,name,round(time.monotonic()-t0,2),json.dumps(stat),flush=True)
        if name=='equal' and train=='composite':
            rec['historical']=classic(X,w,level)
            print('history',rec['historical'],flush=True)
    return rec
def run(folder,targets,out):
    verified(folder)
    d=sample(folder,'NHANES3');e=sample(folder,'NHANES4')
    print('counts',len(d),len(e),int(d.composite.sum()),int(e.composite.sum()),int(d.restricted.sum()),int(e.restricted.sum()),flush=True)
    assert (len(d),len(e),d.composite.sum(),e.composite.sum())==(13793,16531,1091,1150)
    if 'official' in targets:
        from link import compare
        for f in (d,e):compare(folder,f)
    result=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,runs=[])
    for train in targets:
        result['runs'].append(analyze(d,e,train))
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=ROOT.parent/'data')
    p.add_argument('--targets',nargs='+',choices=['composite','restricted','official'],default=['composite','restricted'])
    p.add_argument('--out',type=Path,default=ROOT/'aggregate.json')
    args=p.parse_args()
    with threadpool_limits(limits=1):run(args.source,args.targets,args.out)
