"""Eğitim ve test verisine dokunmadan eski pilot ve referanslarda kontrol farkları."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter
from scripts.e5_secim import satir
from src.anlam_koruma import ek_denetim

BASE=Path(__file__).resolve().parents[1]/'data/processed/e5_aday'
OUT=BASE/'anlam_v1'

def oku(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def main():
    once=OUT/'once.zip'
    if hashlib.sha256(once.read_bytes()).hexdigest()!='6fe7b8d2d436a52a052c5940c0014fb723e1cea09b349292c6f580a220102788':
        raise ValueError("Önceki pilot paketi doğrulanamadı")
    sys.path.insert(0,str(once))
    try:
        import e5_secim as eski
        assert str(once) in eski.__file__ and str(once) in eski.ak.__file__
    finally:
        sys.path.pop(0)
    val=BASE/'deney_v2/dogrulama.csv'
    assert val.read_bytes()==(BASE/'deney_v1/dogrulama.csv').read_bytes()
    esleme=BASE/'pilot_analiz/esleme.csv'
    if hashlib.sha256(esleme.read_bytes()).hexdigest()!='54221608289125aa3772ee37b18d68fa70bf6478ea93112af54da3ae3e07210c':
        raise ValueError("Pilot eşleşmeleri veya NLI değerleri değişmiş")
    rows=oku(esleme)
    refs=oku(val)
    assert len(rows)==len(refs)==436
    assert all(x['original']==y['original'] and x['simplified']==y['simplified'] for x,y in zip(rows,refs))
    modern=[x for x in rows if x['kaynak_turu']=='val_modern']
    scores=oku(BASE/'deney_v1/val_nli.csv')
    assert len(modern)==len(scores)==300
    notes={x['no']:x for x in oku(BASE/'pilot_analiz/vaka_notlari.csv')}
    result=[]
    for i,(x,y) in enumerate(zip(modern,scores)):
        assert int(y['id'])==i
        for tip,field,z,keys in [
                ('pilot','pilot',x,('ileri','geri','celiski_ileri','celiski_geri')),
                ('referans','simplified',y,('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk'))]:
            a,b=x['original'],x[field]
            nli=[float(z[k]) for k in keys]
            old=eski.satir(a,b,nli)
            neden={}
            new=satir(a,b,nli,aciklama=neden)
            assert bool(neden['kritik_neden'])==bool(new['kritik'])
            result.append(dict(tip=tip,no=x['no'],odak=notes.get(x['no'],{}).get('odak',''),
                               once=old['kritik'],sonra=new['kritik'],nli=new['nli_risk'],
                               sayi_sure=new['sayi_sure'],ek=" | ".join(ek_denetim(a,b)[0]),**neden,
                               kaynak=a,metin=b))
    summary={}
    for tip in ('pilot','referans'):
        g=[r for r in result if r['tip']==tip]
        summary[tip]=dict(n=len(g),once=sum(r['once'] for r in g),sonra=sum(r['sonra'] for r in g),
            yeni=[r['no'] for r in g if r['sonra'] and not r['once']],
            kalkan=[r['no'] for r in g if r['once'] and not r['sonra']],
            yalniz_inceleme=[r['no'] for r in g if r['inceleme'] and not (r['sonra'] or r['nli'])],
            nli=sum(r['nli'] for r in g),sayi_sure=sum(r['sayi_sure'] for r in g),
            eski_birlesim=sum(r['once'] or r['nli'] for r in g),
            yeni_birlesim=sum(r['sonra'] or r['nli'] for r in g),
            ek_ornek=dict(Counter('kritik' if r['sonra'] else 'inceleme' if r['inceleme'] else 'sessiz'
                            for r in g if tip=='pilot' and r['odak'] and not (r['once'] or r['nli']))))
    assert (summary['pilot']['once'],summary['pilot']['nli'])==(39,92)
    assert (summary['referans']['once'],summary['referans']['nli'])==(20,37)
    with (OUT/'karsilastirma.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
    (OUT/'ozet.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(summary)

if __name__=='__main__':
    main()
