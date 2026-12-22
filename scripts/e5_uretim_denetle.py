"""Eski E5 arşivinde metin denetimi ve token düzeyinde tekrar kuralı karşılaştırması."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer
from zipfile import ZipFile
from src.uretim_koruma import riskler, _pencereler, PENCERE

BASE=Path(__file__).resolve().parents[1]/'data/processed/e5_aday'
OUT=BASE/'uretim_v1'


def oku(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def yaz(p,xs):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=xs[0].keys())
        w.writeheader()
        w.writerows(xs)


def engel(src,tgt,n,izinli=False):
    # Yalnız sabit çıktıdaki bir sonraki token engellenir miydi?
    izin=Counter(_pencereler(src,n)) if izinli else {}
    return int(any(v>max(1,izin.get(p,0)) for p,v in Counter(_pencereler(tgt,n)).items()))


def main():
    OUT.mkdir(exist_ok=True)
    ar=BASE/'pilot_analiz/esleme.csv'
    assert hashlib.sha256(ar.read_bytes()).hexdigest()=='54221608289125aa3772ee37b18d68fa70bf6478ea93112af54da3ae3e07210c'
    with ZipFile(BASE/'pilot/E5_pilot_veri.zip') as z:
        tok=Tokenizer.from_str(z.read("tokenizer.json").decode())
    tok.no_padding()
    tok.no_truncation()
    xs=[]
    once={x['no']:x for x in oku(BASE/'anlam_v1/karsilastirma.csv') if x['tip']=='pilot'}
    for r in oku(ar):
        if r['kaynak_turu']!='val_modern':
            continue
        a=r['original']
        src=tok.encode('sadeleştir: '+a,add_special_tokens=False).ids
        for tip in ('pilot','simplified'):
            b=r[tip]
            tgt=tok.encode(b,add_special_tokens=False).ids
            bulgu=riskler(a,b)
            alanlar={k:int(any(x.startswith(k) for x in bulgu)) for k in ('tekrar','kesik','eksik','bent')}
            xs.append(dict(no=r['no'],tip=tip,kelime=len(a.split()),**alanlar,
                           risk=int(bool(bulgu)),sabit4=engel(src,tgt,4),sabit6=engel(src,tgt,6),
                           kaynak8=engel(src,tgt,8,True),kaynak10=engel(src,tgt,PENCERE,True),
                           aciklama=' | '.join(bulgu),
                           kaynak=a,metin=b))
    assert len(xs)==600
    yaz(OUT/'arsiv.csv',xs)
    rap={}
    for tip in ('pilot','simplified'):
        gr=[x for x in xs if x['tip']==tip]
        rap[tip]={k:sum(r[k] for r in gr) for k in ('risk','tekrar','kesik','eksik','bent','sabit4','sabit6','kaynak8','kaynak10')}
        rap[tip]['uzun_risk']=sum(r['risk'] for r in gr if r['kelime']>=40)
        if tip=='pilot':
            rap[tip]['yeni_kritik']=[r['no'] for r in gr if r['risk'] and once[r['no']]['sonra']=='0']
    if (OUT/'e3_uretim.csv').exists():
        e3=oku(OUT/'e3_uretim.csv')
        assert len(e3)==20 and len({(r['no'],r['ayar']) for r in e3})==20
        for r in e3:
            r['risk']=' | '.join(riskler(r['kaynak'],r['cikti'],bool(int(r['eos']))))
        yaz(OUT/'e3_karsilastirma.csv',e3)
        baz={r['no']:r['cikti'] for r in e3 if r['ayar']=='serbest'}
        for ayar in ('serbest','sabit4','sabit6','kaynak8'):
            gr=[r for r in e3 if r['ayar']==ayar]
            rap[ayar]=dict(risk=sum(bool(r['risk']) for r in gr),eos=sum(int(r['eos']) for r in gr),
                           fark=[r['no'] for r in gr if r['cikti']!=baz[r['no']]])
    (OUT/'ozet.json').write_text(json.dumps(rap,indent=2,ensure_ascii=False),encoding='utf-8')
    print(rap)

if __name__=='__main__':
    main()
