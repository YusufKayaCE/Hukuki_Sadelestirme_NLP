"""Kör metin incelemesi için sabit, orantılı örneklem."""
from pathlib import Path
import hashlib, csv, random
from collections import defaultdict, Counter

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/processed/e5_aday/son_84'
OUT=BASE.parent/'deney_v1'

def oku(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def yaz(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def boy(x):
    n=len(x['original'].split())
    return '1-19' if n<20 else '20-39' if n<40 else '40+'

def ornek():
    assert hashlib.sha256((BASE/'egitim.csv').read_bytes()).hexdigest()=='4aae4db2447498c437b05c9261bc802ba187c3740c0c824d87ff107d63eaddad'
    rows=oku(BASE/'egitim.csv')
    g=defaultdict(list)
    for x in rows:
        g[x['kanun'],boy(x)].append(x)
    q={k:200*len(v)/len(rows) for k,v in g.items()}
    n={k:int(v) for k,v in q.items()}
    for k in sorted(q,key=lambda k:n[k]-q[k])[:200-sum(n.values())]:
        n[k]+=1
    rng=random.Random(20261218)
    a=[x for k in sorted(g) for x in rng.sample(g[k],n[k])]
    rng.shuffle(a)
    return a

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    yaz('kor_200.csv',[dict(no=i,kaynak=x['original'],hedef=x['simplified']) for i,x in enumerate(ornek(),1)])
