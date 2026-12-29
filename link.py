"""Compare five public-use mortality files against BioAge on included records only."""
from pathlib import Path
import sys,hashlib,json,datetime
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
import numpy as np,pandas as pd
def compare(folder,f):
    meta=json.loads((root/'official-sources.json').read_text(encoding='utf-8-sig'))
    expected={q['file']:q['sha256'] for q in meta}
    def field(s):return int(s) if s.strip().isdigit() else -1
    # CDC SAS_ReadInProgramAllSurveys.sas, 1-based SEQN 1-6, eligibility 15,
    # status 16, leading cause 17-19, months 43-45 and 46-48. Lines are right-trimmed.
    lookup={}
    for year in sorted(f.year.unique().astype(int)):
        name='NHANES_'+('III' if year==1991 else f'{year}_{year+1}')+'_MORT_2019_PUBLIC.dat'
        b=(folder/name).read_bytes()
        if hashlib.sha256(b).hexdigest()!=expected[name]:raise ValueError('digest')
        for ln in b.splitlines():
            if not 46<=len(ln)<=48 or field(ln[:6])<=0:raise ValueError('format')
            key=str(year)+'_'+str(field(ln[:6]))
            if key in lookup:raise ValueError('duplicate linkage')
            lookup[key]=[field(ln[a:b]) for a,b in [(14,15),(15,16),(16,19),(42,45),(45,48)]]
    a=np.array([lookup[key] for key in f.sampleID])
    elig,status,cause,intmonths,exmonths=a.T
    if not ((elig==1)&np.isin(status,[0,1])&(exmonths>=0)&(intmonths>=0)).all():
        raise ValueError('missing official outcome')
    death=(status==1)&(exmonths<=96)
    f['official']=death.astype(int)
    raw=f.status.to_numpy()
    time=f.time.to_numpy()
    C=f.composite.to_numpy();R=f.restricted.to_numpy()
    bad=int(((status==0)&(exmonths<96)).sum())
    if bad:raise ArithmeticError('censored before 96 months')
    def profile(indices):
        def n(cond):return int(np.sum(indices&cond))
        return dict(n=int(indices.sum()),linked_events=n(death),derived_events=n(C==1),
              restricted_events=n(R==1),full_status_mismatch=n(status!=(f.status.eq(1)|f.ucod_leading.notna()).to_numpy(int)),
              raw_status_mismatch=n(raw!=status),time_exm_mismatch=n(exmonths!=time),time_int_mismatch=n(intmonths!=time),
              before96_censored=n((status==0)&(exmonths<96)),derived_extra=n((C==1)&~death),derived_missing=n((C==0)&death),
              restricted_extra=n((R==1)&~death),restricted_missing=n((R==0)&death))
    ans={str(y):profile(f.year.to_numpy()==y)for y in sorted(f.year.unique().astype(int))}
    ans['all']=profile(np.ones(len(f),bool))
    mis=exmonths!=time
    if mis.any():
        ans['timing']=dict(first_cdc=float(exmonths[mis].min()),last_cdc=float(exmonths[mis].max()),
            first_source=float(time[mis].min()),last_source=float(time[mis].max()),cdc_alive=int((mis&(status==0)).sum()),
            cdc_dead=int((mis&(status==1)).sum()),n_distinct=int(np.unique(time[mis]).size),
            common_differences=pd.Series(time[mis]-exmonths[mis]).value_counts().head(4).to_dict(),
            crossing_months={str(h):int((((time<=h)!=(exmonths<=h))&(status==1)).sum()) for h in [12,24,36,48,60,72,84,96,120,144,168,192,216,240,300]})
        print('time mismatch',ans['timing'])
    return ans

if __name__=='__main__':
    from replicate import sample,verified
    folder=root.parent/'data'
    verified(folder)
    out={}
    for label in ['NHANES3','NHANES4']:
        f=sample(folder,label)
        out[label]=compare(folder,f)
        print(label,out[label]['all'],flush=True)
    (root/'linkage.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
