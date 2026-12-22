"""python -X utf8 -B -m data.processed.e5_aday.pilot_analiz.yeniden_nli"""
from .sira_kontrol import D,a,b,order,top,sim,n,rows,lens,torch
from scripts.e5_secim import NLI
from scripts.e5_ciftler import MODEL
from scripts.e5_incele import yaz
from hashlib import sha256
import csv,json,zipfile
def mapping():
    z=next(D.glob('E5_pilot_sonuc*.zip'))
    assert sha256(z.read_bytes()).hexdigest()=='b68b85c8033b3dc4286914e9dbd9319270409a879893597804c0b0fa0613da0a'
    with zipfile.ZipFile(z) as f: rap=json.loads(f.read('pilot_rapor.json'))
    with zipfile.ZipFile(D.parent/'pilot_drive/E5_pilot_veri.zip') as f:
        assert {k:sha256(f.read(k)).hexdigest() for k in f.namelist()}==rap['dosyalar']
    val=list(csv.DictReader((D.parent/'deney_v2/dogrulama.csv').open(encoding='utf-8-sig')))
    assert n==len(val)==436 and all(all(x[k]==r[k] for k in ['original','simplified','kanun','madde','kaynak_turu']) for x,r in zip(val,rows))
    # CPU random state: train loader base seed, train permutation, prediction loader base seed
    g=torch.Generator().manual_seed(42)
    torch.empty((),dtype=torch.int64).random_(generator=g)
    torch.randperm(2970,generator=g)
    torch.empty((),dtype=torch.int64).random_(generator=g)
    h=torch.Generator().manual_seed(42)
    torch.rand(2973,generator=h)
    assert torch.equal(g.get_state(),h.get_state())
    s=order(2973)
    assert s==top.tolist() and len(set(s))==n
    return s,rap
if __name__=='__main__':
    s,rap=mapping()
    fn=NLI(MODEL)
    results=[]
    for i,r in enumerate(rows):
        j=s.index(i)
        p=fn(a[i],b[j]) if r['kaynak_turu']=='val_modern' else ['']*4
        results.append(dict(no=i+1,cikti_no=j+1,token=lens[i],benzerlik=round(sim[j,i],6),
            ikinci=round(sorted(sim[j])[-2],6),**{k:r[k] for k in ['kaynak_turu','kanun','madde','original','simplified']},
            pilot=b[j],ileri=p[0],geri=p[1],celiski_ileri=p[2],celiski_geri=p[3]))
        if (i+1)%100==0: print(i+1,flush=True)
    yaz(D/'esleme.csv',results)
