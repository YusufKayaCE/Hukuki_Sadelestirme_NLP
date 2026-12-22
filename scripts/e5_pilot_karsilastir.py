"""python -X utf8 -B -m scripts.e5_pilot_karsilastir --nli   ardından aynı komut bayraksız."""
import csv
import hashlib
import io
import json
import sys
import zipfile
from statistics import mean

import numpy as np
from tokenizers import Tokenizer
from scripts.e5_ciftler import D, MODEL
from scripts.e5_secim import NLI, satir, puan, REV
from src.uretim_koruma import riskler

OUT = D/'pilot_karsilastirma_v3'
OLD = D/'pilot_analiz'
NEW = 'E5_pilot_sonuc_20261220_211120_607024.zip'
NAMES = ['ileri','geri','celiski_ileri','celiski_geri']


def sha(b):
    return hashlib.sha256(b).hexdigest()


def oku(b):
    return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))


def yaz(ad,rows):
    with (OUT/ad).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def dogrula():
    from data.processed.e5_aday.pilot_analiz.yeniden_nli import mapping, b
    perm,r2=mapping()
    blob=(OLD/'esleme.csv').read_bytes()
    assert sha(blob)=='54221608289125aa3772ee37b18d68fa70bf6478ea93112af54da3ae3e07210c'
    rows2=oku(blob)
    assert sha((OUT/NEW).read_bytes())=='0cb034939a9620beac372155fe6abeced8ad3a57c8def97f053720314f4859c5'
    with zipfile.ZipFile(OUT/NEW) as z:
        assert z.testzip() is None and len(z.namelist())==3
        r3=json.loads(z.read('pilot_rapor.json'))
        rows3=oku(z.read('dogrulama_ciktilari.csv'))
        log=oku(z.read('egitim_gecmisi.csv'))
        print('V3',log[:1],log[-2:])
        assert all(np.isfinite(float(x)) for row in log for x in row.values() if x)
    for key in ('dosyalar','model_rev','ayar','uretim','nli_rev','limit','agirlik','surumler'):
        assert r2[key]==r3[key],key
    assert r3['nli_rev']==REV and r3['adim']==r2['adim']==186
    with zipfile.ZipFile(D/'pilot_drive/E5_pilot_veri.zip') as z:
        tok=Tokenizer.from_str(z.read('tokenizer.json').decode())
    tok.no_padding()
    tok.no_truncation()
    val=(D/'deney_v2/dogrulama.csv').read_bytes()
    assert sha(val)==r3['dosyalar']['dogrulama.csv']
    ds=oku(val)
    assert len(ds)==len(rows2)==len(rows3)==len({r['ornek_id'] for r in rows3})==436
    for i,(s,x,y) in enumerate(zip(ds,rows2,rows3)):
        assert all(s[k]==x[k]==y[k] for k in ('original','simplified','kanun','madde','kaynak_turu'))
        assert int(x['no'])==i+1 and x['pilot']==b[perm.index(i)]
        assert int(y['tahmin_no'])==i+1 and int(y['adim'])==186
        assert y['dogrulama_sha256']==sha(val) and y['ornek_id']==sha(y['original'].encode())
        assert json.loads(y['etiket_ids'])==tok.encode(s['simplified']).ids
    return rows2,rows3,r2,r3


def nli_uret():
    x,y,*_=dogrula()
    nli=NLI(MODEL)
    rows=[]
    for i,(a,b) in enumerate(zip(x,y),1):
        if a['kaynak_turu']!='val_modern':
            continue
        for v,r in [('v2',a),('v3',b)]:
            p=nli(r['original'],r['pilot'])
            if v=='v2':
                assert np.allclose(p,[float(a[k]) for k in NAMES],atol=1e-5),i
            rows.append(dict(no=i,surum=v,cikti_sha=sha(r['pilot'].encode()),**dict(zip(NAMES,p))))
        if i%50==0:
            print(i,flush=True)
    assert len(rows)==600
    yaz('nli.csv',rows)


if __name__=='__main__' and '--nli' in sys.argv:
    nli_uret()

def compare():
    from data.processed.e5_aday.pilot_analiz.analiz import metrikler
    fn=metrikler()
    a,b,ra,rb=dogrula()
    p={(int(x['no']),x['surum']):x for x in oku((OUT/'nli.csv').read_bytes())}
    assert len(p)==600
    ilk=oku((OLD/'satirlar.csv').read_bytes())
    assert len(ilk)==436
    pairs=[]
    ortak={'v2':[],'v3':[]}
    for i,(u,v,ilk_satir) in enumerate(zip(a,b,ilk),1):
        s,t=u['original'],u['simplified']
        assert ilk_satir['original']==s and ilk_satir['pilot']==u['pilot']
        n=len(s.split())
        modern=u['kaynak_turu']=='val_modern'
        row=dict(no=i,ornek_id=v['ornek_id'],tur=u['kaynak_turu'],kanun=u['kanun'],madde=u['madde'],
                 kelime=n,boy='40+' if n>=40 else ('20-39' if n>=20 else '1-19'),
                 kaynak=s,referans=t,v2=u['pilot'],v3=v['pilot'],ayni_cikti=int(u['pilot']==v['pilot']),
                 taban=fn['sari'](s,s,t))
        for ver,r,rap in [('v2',u,ilk_satir),('v3',v,v)]:
            h=r['pilot']
            sari=fn['sari'](s,h,t)
            assert abs(float(rap['sari'])-sari)<1e-6
            fields=dict(sari=sari,ortak=100*fn['copy_ratio'](s,h),atesman=fn['atesman'](h)-fn['atesman'](s),
                        yari=int(len(h.split())<n/2),tam=int(h==s))
            if modern:
                assert p[i,ver]['cikti_sha']==sha(h.encode())
                val=tuple(float(p[i,ver][k]) for k in NAMES)
                notlar={}
                sorun=riskler(s,h)
                deger=satir(s,h,val,aciklama=notlar,uretim_riskleri=sorun)
                ortak[ver].append(deger)
                fields.update(**deger,**notlar,uretim=int(bool(sorun)),
                    herhangi=int(bool(deger['kritik'] or deger['nli_risk'])),
                    eski_nli=int(float(rap['nli_risk'])),eski_anlam=float(rap['anlam']),
                    eski_kritik=int(float(rap['kritik'])),eski_olumsuz=int(float(rap['olumsuz'])),
                    eski_sayi_sure=int(float(rap['sayi_sure'])),
                    **{k:int(any(x.startswith(k) for x in sorun)) for k in ('tekrar','kesik','eksik','bent')})
            row.update({ver+'_'+k:w for k,w in fields.items()})
        pairs.append(row)
    yaz('eslesmis_436.csv',pairs)
    m=[r for r in pairs if r['tur']=='val_modern']
    assert len(m)==300 and sum(r['kelime']>=40 for r in m)==37
    yaz('riskli_v3.csv',[r for r in m if r['v3_herhangi']])
    def group(ad,rows):
        d=dict(grup=ad,n=len(rows),ortak_cikti=sum(r['ayni_cikti'] for r in rows),taban=round(mean(r['taban'] for r in rows),2))
        for key in ('sari','atesman','ortak','tam','yari','uretim','tekrar','kesik','eksik','bent',
                    'kritik','nli_risk','olumsuz','sayi_sure','herhangi','eski_nli','eski_kritik','eski_olumsuz','eski_sayi_sure'):
            if 'v2_'+key not in rows[0]:continue
            for v in ('v2','v3'):
                k=v+'_'+key
                d[k]=round(mean(r[k] for r in rows),3) if key in ('sari','atesman','ortak') else sum(r[k] for r in rows)
        return d
    groups=[group('modern',m),group('eski_yeni',pairs[:136])]
    for k in ('boy','kanun'):
        for value in sorted({r[k] for r in m}):
            groups.append(group(k+' '+value,[r for r in m if r[k]==value]))
    yaz('gruplar.csv',groups)
    stats={}
    for ver in ('v2','v3'):
        def items(alan):
            return [r[ver+'_'+alan] for r in m]
        stats[ver]=puan(ortak[ver],round(mean(items('sari')),2),rb['limit'])
        stats[ver].update(nli_uyusmayan=[r['no'] for r in m if r[ver+'_eski_nli']!=r[ver+'_nli_risk']],
            anlam_ortalama_mutlak_fark=mean(abs(a-b) for a,b in zip(items('anlam'),items('eski_anlam'))))
    # Aynı kanun ve maddeye ait satırları birlikte örnekle.
    ids=sorted(set((r['kanun'],r['madde']) for r in m))
    indices=[ids.index((r['kanun'],r['madde'])) for r in m]
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=10000)[:,indices]
    stats['madde_sayisi']=len(ids)
    for k in ('sari','atesman','kritik','nli_risk','herhangi','uretim','olumsuz','sayi_sure','eski_kritik','eski_nli','eski_olumsuz'):
        diff=np.array([r['v3_'+k]-r['v2_'+k] for r in m])
        ci=np.quantile(weights@diff/weights.sum(axis=1),[.025,.975])
        stats[k]=dict(artan=int((diff>1e-9).sum()),azalan=int((diff<-1e-9).sum()),fark=float(diff.mean()),aralik=ci.tolist())
    assert round(groups[0]['v3_sari'],2)==rb['metrik']['sari_modern']
    assert round(groups[0]['v2_sari'],2)==43.68
    assert groups[0]['v3_eski_nli']==92 and groups[0]['v3_eski_kritik']==38
    (OUT/'ozet.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(groups[:2],stats)


if __name__=='__main__' and '--nli' not in sys.argv:
    compare()
