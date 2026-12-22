"""Pilot kaynağı ve eğitim verisi için karşılaştırılabilir uzunluk ve yapı grupları."""
import re
from statistics import mean
from scripts.e5_pilot_karsilastir import D, OUT as V3, oku
from scripts.e5_pilot_agirlik_analiz import OUT, yaz
from src.anlam_koruma import _bentler, kucuk

def cumleler(x):
    return len(re.findall(r"[.!?]+(?=\s|$)",x))

def ozellikler(x):
    n=len(x.split())
    multi=cumleler(x)>1
    bent=bool(_bentler(kucuk(x)))
    return dict(tumu=True,uzun=n>=40,cok_uzun=n>=50,bent=bent,coklu=multi,
                uzun_tek=n>=40 and not multi and not bent,uzun_bilesik=n>=40 and (multi or bent),
                kisa_bilesik=n<40 and (multi or bent),rakam=bool(re.search(r'\d',x)))

def main():
    train=oku((D/'deney_v2/egitim.csv').read_bytes())
    data=oku((D/'deney_v2/dogrulama.csv').read_bytes())
    modern=[r for r in data if r['kaynak_turu']=='val_modern']
    assert len(train)==2970 and len(modern)==300
    assert not {r['original'] for r in train}.intersection(r['original'] for r in data)
    assert not {(r['kanun'],r['madde']) for r in train}.intersection((r['kanun'],r['madde']) for r in modern)
    t=[ozellikler(r['original']) for r in train]
    m=[ozellikler(r['original']) for r in modern]
    path=OUT/'eslesmis_436.csv'
    pilots=['v2','v3']+(['v5'] if path.exists() else [])
    rows=oku((path if path.exists() else V3/'eslesmis_436.csv').read_bytes())[136:]
    assert all(a['kaynak']==b['original'] for a,b in zip(rows,modern,strict=True))
    result=[]
    for grup in t[0]:
        sec=[r for r,k in zip(rows,m) if k[grup]]
        egitim=[r for r,k in zip(train,t) if k[grup]]
        line=dict(grup=grup,egitim=len(egitim),egitim_yuzde=round(100*len(egitim)/len(train),2),
            modern=len(sec),modern_yuzde=round(100*len(sec)/len(rows),2),
            egitim_bolme=sum(cumleler(r['original'])<cumleler(r['simplified']) for r in egitim),
            referans_bolme=sum(cumleler(r['kaynak'])<cumleler(r['referans']) for r in sec))
        for v in pilots:
            line[v+'_bolme']=sum(cumleler(r['kaynak'])<cumleler(r[v]) for r in sec)
            for k in ('kritik','nli_risk','herhangi','uretim','olumsuz'):
                line[v+'_'+k]=sum(int(r[v+'_'+k]) for r in sec)
            line[v+'_sari']=round(mean(float(r[v+'_sari']) for r in sec),2) if sec else ''
        result.append(line)
    yaz('dagilim.csv',result)
    if path.exists():
        secilen=[]
        for r,k in zip(rows,m,strict=True):
            nedenler=[]
            if r['v5_olumsuz']=='1': nedenler.append('olumsuzluk')
            if r['v5_sayi_sure']=='0': nedenler.append('sayı veya süre')
            if k['uzun_bilesik']: nedenler.append('uzun bileşik')
            if r['no'] in ('160','291'): nedenler.append('uyarısız anlam kaybı')
            if nedenler:
                secilen.append(dict(neden=' | '.join(nedenler),**r))
        assert len({x['no'] for x in secilen})==len(secilen)
        yaz('oncelikli.csv',secilen)

if __name__=='__main__':
    main()
