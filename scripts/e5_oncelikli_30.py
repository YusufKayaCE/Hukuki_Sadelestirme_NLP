"""python -X utf8 -B -m scripts.e5_oncelikli_30. Sadece analiz dosyası yazar."""
import csv, re
from pathlib import Path
from collections import Counter
from src.anlam_koruma import kucuk, _sureler
from scripts.e5_secim import satir
from src.uretim_koruma import riskler

base=Path(__file__).resolve().parents[1]/'data/processed/e5_aday'
pilot=base/'pilot_analiz_v5'
out=base/'pilot_inceleme_30'

def oku(ad):
    with ad.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def yaz(ad,rows):
    with (out/ad).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def dene(s,t):
    a,b=kucuk(s),kucuk(t)
    sonuc=[]
    if re.search(r'\byazılı veya sözlü\b',a) and re.search(r'\byazılı veya özlü\b',b):
        sonuc.append('sözlü-özlü')
    if 'deniz, hava veya demiryolu' in a and not re.search(r'\bdeniz\b',b):
        sonuc.append('deniz eksik')
    if 'cezaya hükmolunmaz' in a and re.search(r'\bceza verilir\b',b):
        sonuc.append('cezasızlık ters')
    if 'geçmeksizin' in a and re.search(r'\bgeçmeksiz\b',b):
        sonuc.append('eksik ek')
    if 'söz konusu' in a and 'iş konusu' in b:
        sonuc.append('söz-iş')
    return ', '.join(sonuc)

def sure(s):
    return _sureler(re.sub(r'\b(üç|iki|dört|\d+) ayın(?= geçmesi\b)',r'\1 ay',kucuk(s)))

def main():
    r=oku(pilot/'oncelikli.csv')
    m=[x for x in oku(pilot/'eslesmis_436.csv') if x['tur']=='val_modern']
    assert len(m)==300
    lines=[s.split('|') for s in (out/'teshis.txt').read_text(encoding='utf8').splitlines()]
    assert len(lines)==len(r)==len(set(x['no'] for x in r))==30
    cases=[]
    for x,(no,tur,bulgu,sebep,cozum,test) in zip(r,lines,strict=True):
        assert x['no']==no and x['v5_eos']=='1'
        assert next(z for z in m if z['no']==no)=={k:v for k,v in x.items() if k!='neden'}
        cases.append(dict(no=no,tur=tur,bulgu=bulgu,olasi_neden=sebep,onerilen_islem=cozum,kabul_testi=test,
                          **{k:x[k] for k in ('kanun','madde','kaynak','referans','v2','v3','v5','v5_token','v5_kritik_neden','v5_nli_risk','v5_colab_nli')}))
    yaz('inceleme_30.csv',cases)
    bulgular=[]
    for x in m:
        s=x['kaynak']
        for k in ('v5','referans'):
            t=x[k]
            fark=_sureler(kucuk(s))!=_sureler(kucuk(t))
            yeni=sure(s)!=sure(t)
            uyari=dene(s,t)
            if uyari or fark!=yeni:
                bulgular.append(dict(no=x['no'],metin=k,uyari=uyari,eski_sure_farki=int(fark),deneme_sure_farki=int(yeni),kaynak=s,cikti=t))
    yaz('deneme.csv',bulgular)
    assert sure('üç ayın geçmesi')==sure('üç ay geçmesi')
    assert all(sure('üç ayın geçmesi')!=sure(t) for t in ('iki ay geçmesi','üç yıl geçmesi','en az üç ay geçmesi'))
    for x in m:
        s,t=x['kaynak'],x['v5']
        assert satir(s,t,(1,1,0,0),uretim_riskleri=riskler(s,t,True))['kritik']==int(x['v5_kritik'])
    print(Counter(z['tur'] for z in cases))
    print([(x['no'],x['metin'],x['uyari'],x['eski_sure_farki'],x['deneme_sure_farki']) for x in bulgular])
    print('Aynı',sum(x['v3']==x['v5'] for x in r),'Sinyaller',Counter((x['v5_kritik'],x['v5_nli_risk']) for x in r))

if __name__=='__main__':
    main()
