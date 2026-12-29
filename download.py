"""Fetch only the pinned public files and verify both size bounds and SHA-256."""
from pathlib import Path
import csv,hashlib,re,urllib.request
root=Path(__file__).resolve().parent
def download():
    base=root.parent/'data'
    base.mkdir(exist_ok=True)
    with (root/'sources.csv').open(encoding='utf-8-sig') as fp:rows=list(csv.DictReader(fp))
    if len(rows)!=10:raise ValueError('source count')
    for r in rows:
        name=r['file']
        if not re.fullmatch(r'NHANES[34]\.rda|DEMO_[B-I]\.xpt\.gz',name):raise ValueError('name')
        if not r['url'].startswith(('https://raw.githubusercontent.com/dayoonkwon/BioAge/',
                                    'https://raw.githubusercontent.com/protobi/nhanes-continuous/')):
            raise ValueError('unexpected URL')
        dst=base/name
        if dst.exists():b=dst.read_bytes()
        else:
            with urllib.request.urlopen(r['url'],timeout=60) as h:b=h.read(8_000_000)
        if hashlib.sha256(b).hexdigest()!=r['sha256']:raise ValueError('digest '+name)
        if not dst.exists():dst.write_bytes(b)
        print('verified',name,len(b))
if __name__=='__main__':download()
