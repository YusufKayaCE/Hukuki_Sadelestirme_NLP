"""Önce --referans, sonra <Drive sonuç ZIP> ile çalıştırın. Ağırlık kaydı önceden doğrulanır."""
import json
import shutil
import sys
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import numpy as np
from scripts.e5_pilot_karsilastir import OUT as V3, NEW, NAMES, MODEL, oku, sha, NLI, satir, puan, riskler
from scripts.e5_pilot_agirlik_analiz import OUT, yaz

def referans():
    OUT.mkdir(exist_ok=True)
    fn=NLI(MODEL)
    rows=[]
    for r in oku((V3/'eslesmis_436.csv').read_bytes()):
        if r['tur']!='val_modern':
            continue
        x,y=r['kaynak'],r['referans']
        p=fn(x,y)
        notlar={}
        sorun=riskler(x,y)
        m=satir(x,y,p,aciklama=notlar,uretim_riskleri=sorun)
        rows.append(dict(no=r['no'],ornek_id=r['ornek_id'],**dict(zip(NAMES,p)),**m,**notlar,
                         uretim=int(bool(sorun)),herhangi=int(bool(m['kritik'] or m['nli_risk']))))
    assert len(rows)==300
    yaz('referans.csv',rows)
    print({k:sum(x[k] for x in rows) for k in ('kritik','nli_risk','olumsuz','sayi_sure','uretim','herhangi')})

if __name__=='__main__' and '--referans' in sys.argv:
    referans()

def v5_oku(path):
    kayit=json.loads((OUT/'kayit.json').read_text(encoding='utf8'))
    with ZipFile(path) as z:
        assert z.testzip() is None and set(z.namelist())=={'pilot_rapor.json','dogrulama_ciktilari.csv','egitim_gecmisi.csv'}
        r=json.loads(z.read('pilot_rapor.json'))
        veri=oku(z.read('dogrulama_ciktilari.csv'))
        log=oku(z.read('egitim_gecmisi.csv'))
        assert all(np.isfinite(float(x)) for row in log for x in row.values() if x)
    with ZipFile(V3/NEW) as z:
        r3=json.loads(z.read('pilot_rapor.json'))
        eski=oku(z.read('dogrulama_ciktilari.csv'))
        log3=oku(z.read('egitim_gecmisi.csv'))
    assert r['model_klasoru']==kayit['model'] and r['model_sha256']==kayit['dosyalar']['model.safetensors']
    assert r['dosyalar']==kayit['paket'] and r['adim']==kayit['adim']==186
    assert r['egitim']==kayit['egitim'] and r['tekrar_penceresi']==10
    assert r['model_rev']==r3['model_rev'] and r['nli_rev']==r3['nli_rev']
    for k in ('ayar','uretim'):
        assert r[k]==kayit[k]==r3[k]
    for k in ('egitim.csv','dogrulama.csv','tokenizer.json'):
        assert r['dosyalar'][k]==r3['dosyalar'][k]
    assert len(veri)==len(eski)==436
    for i,(a,b) in enumerate(zip(eski,veri),1):
        assert all(a[k]==b[k] for k in ('ornek_id','kanun','madde','original','simplified','kaynak_turu',
                                      'etiket_ids','dogrulama_sha256','adim'))
        assert int(b['tahmin_no'])==i and int(b['eos']) in (0,1) and 0<int(b['uretim_token'])<=255
    if path.resolve()!=(OUT/path.name).resolve():
        shutil.copyfile(path,OUT/path.name)
        assert sha((OUT/path.name).read_bytes())==sha(path.read_bytes())
    egitim=[dict(adim=q['step'],v3_loss=q['loss'],v5_loss=w['loss'],v3_grad=q['grad_norm'],
                 v5_grad=w['grad_norm'],v3_lr=q['learning_rate'],v5_lr=w['learning_rate'])
            for q,w in zip(log3,log,strict=True) if q['step']==w['step']]
    assert len(egitim)==len(log) and int(egitim[-1]['adim'])==186
    yaz('egitim.csv',egitim)
    return r,veri


def aralik(rows,k,v):
    groups=sorted({(r['kanun'],r['madde']) for r in rows})
    no=[groups.index((r['kanun'],r['madde'])) for r in rows]
    diff=np.array([float(r['v5_'+k])-float(r[v+'_'+k]) for r in rows])
    rng=np.random.default_rng(42)
    n=len(groups)
    sample=rng.multinomial(n,np.full(n,1/n),size=10000)
    ort=(sample@np.bincount(no,weights=diff))/(sample@np.bincount(no))
    lo,hi=np.quantile(ort,[.025,.975])
    return dict(baz=v,metrik=k,artan=int((diff>1e-8).sum()),azalan=int((diff<-1e-8).sum()),
                sabit=int((abs(diff)<=1e-8).sum()),fark=round(diff.mean(),6),alt=round(lo,6),ust=round(hi,6))


def analiz(path):
    from data.processed.e5_aday.pilot_analiz.analiz import metrikler
    fn=metrikler()
    rap,veri=v5_oku(path)
    print(rap['metrik'],flush=True)
    rows=oku((V3/'eslesmis_436.csv').read_bytes())
    ref=oku((OUT/'referans.csv').read_bytes())
    cache={x['cikti_sha']+x['no']:tuple(float(x[k]) for k in NAMES)
           for x in oku((V3/'nli.csv').read_bytes())}
    nli=NLI(MODEL)
    modern=[]
    yeni=[]
    degerler=[]
    colab=[]
    for i,(a,b) in enumerate(zip(rows,veri,strict=True),1):
        assert a['ornek_id']==b['ornek_id']
        x,y,t=a['kaynak'],b['pilot'],a['referans']
        s=fn['sari'](x,y,t)
        assert abs(float(b['sari'])-s)<1e-6
        eos=bool(int(b['eos']))
        sorun=riskler(x,y,eos)
        assert b['uretim_riski']==' | '.join(sorun)
        a.update(v5=y,v5_sari=s,v5_atesman=fn['atesman'](y)-fn['atesman'](x),
            v5_ortak=100*fn['copy_ratio'](x,y),v5_tam=int(x==y),v5_yari=int(len(y.split())<len(x.split())/2),
            v5_token=int(b['uretim_token']),v5_eos=int(eos),v5_uretim=int(bool(sorun)),
            fark_v3=int(y!=a['v3']),fark_v2=int(y!=a['v2']))
        for k in ('tekrar','kesik','eksik','bent'):
            assert int(b['uretim_'+k])==int(any(u.startswith(k) for u in sorun))
            a['v5_'+k]=int(b['uretim_'+k])
        if a['tur']!='val_modern':
            continue
        key=sha(y.encode())+str(i)
        p=cache[key] if key in cache else nli(x,y)
        yeni.append(dict(no=i,kaynak='önceki eş metin' if key in cache else 'yeniden',**dict(zip(NAMES,p))))
        notlar={}
        m=satir(x,y,p,aciklama=notlar,uretim_riskleri=sorun)
        assert all(float(b[k])==m[k] for k in m if k not in ('anlam','nli_risk'))
        assert all(b[k]==notlar[k] for k in notlar)
        degerler.append(m)
        colab.append({k:float(b[k]) for k in m})
        a.update({'v5_'+k:v for k,v in {**m,**notlar}.items()})
        a.update(v5_herhangi=int(bool(m['kritik'] or m['nli_risk'])),v5_colab_nli=int(float(b['nli_risk'])),
                 v5_colab_anlam=b['anlam'])
        modern.append(a)
    assert len(modern)==len(ref)==300
    c=puan(colab,rap['metrik']['sari_modern'],rap['limit'])
    assert all(rap['metrik'][k]==v for k,v in c.items())
    assert round(mean(a['v5_sari'] for a in modern),2)==c['sari']
    assert all(a['ornek_id']==b['ornek_id'] for a,b in zip(modern,ref))
    ozet=dict(paket=path.name,sha256=sha(path.read_bytes()),colab=c,
              yerel=puan(degerler,c['sari'],rap['limit']),
              farkli_nli=[a['no'] for a in modern if a['v5_nli_risk']!=a['v5_colab_nli']],
              yeni_nli=len(nli.cache),eos_yok=[a['no'] for a in rows if not a['v5_eos']],
              degisen_modern=[a['no'] for a in modern if a['fark_v3']],
              degisen_tarihsel=[a['no'] for a in rows[:136] if a['fark_v3']])
    yaz('eslesmis_436.csv',rows)
    yaz('nli.csv',yeni)
    yaz('v5_inceleme.csv',[a for a in modern if a['v5_herhangi'] or a['v5_inceleme']])
    yaz('v3_v5_farklar.csv',[a for a in rows if a['fark_v3']] or [dict(notlar='Fark yok')])
    yaz('eslesmis_fark.csv',[aralik(modern,k,v) for v in ('v2','v3') for k in
        ('sari','atesman','olumsuz','kritik','nli_risk','sayi_sure','uretim','herhangi','tekrar','eksik')])
    gruplar=[('modern',modern),('eski_yeni',rows[:136])]
    for key in ('kanun','boy'):
        gruplar.extend((key+' '+g,[r for r in modern if r[key]==g]) for g in sorted({r[key] for r in modern}))
    gruplar.append(('ortak_uyarisiz',[r for r in modern if all(int(r[v+'_herhangi'])==0 for v in ['v2','v3','v5'])]))
    allrows=[]
    for name,g in gruplar:
        for v in ('v2','v3','v5'):
            item=dict(grup=name,surum=v,n=len(g))
            for k in ('sari','atesman','ortak','tam','yari','uretim','tekrar','kesik','eksik','bent','kritik',
                      'nli_risk','olumsuz','sayi_sure','herhangi','kip_kapsam','terim','ayni','bos'):
                vals=[float(r[v+'_'+k]) for r in g if r.get(v+'_'+k,'')!='']
                item[k]=(round(mean(vals),3) if k in ('sari','atesman','ortak') else int(sum(vals))) if vals else ''
            allrows.append(item)
    yaz('gruplar.csv',allrows)
    (OUT/'ozet.json').write_text(json.dumps(ozet,ensure_ascii=False,indent=2),encoding='utf8')
    print(ozet)


if __name__=='__main__' and '--referans' not in sys.argv:
    analiz(Path(sys.argv[1]))
