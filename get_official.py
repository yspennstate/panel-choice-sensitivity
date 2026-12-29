"""Fetch the public NCHS linkage files and check their release digests."""
from pathlib import Path
import hashlib, json, ssl, urllib.request
root=Path(__file__).resolve().parent
data=root.parent/'data'
base='https://ftp.cdc.gov/pub/health_statistics/NCHS/datalinkage/linked_mortality/'
def main():
    import certifi
    ctx=ssl.create_default_context(cafile=certifi.where())
    data.mkdir(exist_ok=True)
    meta=json.loads((root/'official-sources.json').read_text(encoding='utf-8-sig'))
    names={'SAS_ReadInProgramAllSurveys.sas','NHANES_III_MORT_2019_PUBLIC.dat'}
    names.update('NHANES_%s_%s_MORT_2019_PUBLIC.dat'%(y,y+1) for y in (2003,2005,2007,2009))
    if len(meta)!=len(names) or {q['file'] for q in meta}!=names:raise ValueError('unexpected manifest')
    for q in meta:
        name=q['file']
        if q['url']!=base+name:raise ValueError('unexpected source')
        f=data/name
        if f.is_file():b=f.read_bytes()
        else:
            with urllib.request.urlopen(q['url'],context=ctx,timeout=60) as h:b=h.read(q['bytes']+1)
        if len(b)!=q['bytes'] or hashlib.sha256(b).hexdigest()!=q['sha256']:
            raise ValueError('input mismatch '+name)
        if not f.exists():f.write_bytes(b)
        print('verified',name,len(b))
if __name__=='__main__':main()
