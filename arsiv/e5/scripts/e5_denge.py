"""python -X utf8 -B -m scripts.e5_denge"""
import json
import random
import re
from collections import Counter
from statistics import median

from scripts.e5_modern_380 import NEW, OUT, ROOT, D, anahtar, havuz, cakisma, korunan, oku, sha, yaz
from scripts.sade_filtreler import atesman, kopya_orani

DIR = D / 'denge'
TUR = 8
ALAN = {'4721':'Medeni hukuk','4857':'İş hukuku','5237':'Ceza hukuku',
        '5271':'Ceza muhakemesi','6098':'Borçlar hukuku','6100':'Hukuk muhakemesi',
        '6102':'Ticaret hukuku','6502':'Tüketici hukuku'}


def boy(n):
    return next(ad for limit,ad in [(20,'01-19'),(30,'20-29'),(40,'30-39'),
               (50,'40-49'),(float('inf'),'50+')] if n < limit)


def sonlar(s):
    return len(re.findall(r'[.!?]+(?=\s|$)',s))


def profiller():
    if sha(NEW)!='9d196892f52bc5f8e9f26cf3fcda586e11cf9fd29557ef6a9bfabc654d8519fd':
        raise ValueError('Beklenen v2 eğitim dosyası değişmiş')
    veri = oku(NEW)
    inceleme = OUT/'karar_380.csv'
    if sha(inceleme)!=json.loads((OUT/'manifest.json').read_text(encoding='utf8'))[inceleme.relative_to(ROOT).as_posix()]:
        raise ValueError('İnceleme kaydı değişmiş')
    ek = {x['id']:x for x in oku(inceleme) if x['karar']=='eklendi'}
    kaynak, koru = havuz(), korunan()
    say = Counter((x['kanun'],x['madde']) for x in veri)
    profil = []
    for x in veri:
        i,k,m,a,b = (x[col] for col in ('id','kanun','madde','original','simplified'))
        if x['kume']!='egitim' or a!=kaynak[i]['original'] or cakisma(koru,kaynak[i],b):
            raise ValueError(i)
        n,h = len(a.split()),len(b.split())
        oran = kopya_orani(a,b)
        bol = sonlar(b)>sonlar(a)
        uzun = 'kısalma' if h<=n*.9 else 'uzama' if h>=n*1.1 else 'benzer uzunluk'
        uyari = bool(ek.get(i,{}).get('son_uyari'))
        koruma = uyari or oran>=.85 or say[k,m]>=5
        profil.append(dict(id=i,kanun=k,alan=ALAN[k],madde=m,madde_sayisi=say[k,m],
            kaynak_kelime=n,hedef_kelime=h,boy=boy(n),degisim=uzun,bolme=int(bol),
            kopya=round(oran,5),atesman_fark=round(atesman(b)-atesman(a),4),
            uyari=int(uyari),artis_yok=int(koruma)))
    return veri,profil


def planla(p):
    # Her kanunun mevcut payı ile sekizde birin ortasına doğru ilerle.
    # Küçük gruplarda tavanın engellediği pay diğerlerine orantılı aktarılır.
    say = Counter(x['kanun'] for x in p)
    taban = [(1+len(p)/len(say)/say[x['kanun']])/2 for x in p]
    # Uzun ve cümleye bölünmüş örneklerin görünürlüğünü de artır.
    taban = [v*(1.20 if x['kaynak_kelime']>=40 else 1)*(1.12 if x['bolme'] else 1)
             for x,v in zip(p,taban)]
    tavan = [8 if x['artis_yok'] else 12 for x in p]
    sol,sag = 0.,4.
    for _ in range(60):
        t = (sol+sag)/2
        if sum(min(u,max(4,v*t*TUR)) for u,v in zip(tavan,taban))<len(p)*TUR:
            sol=t
        else:
            sag=t
    hedef = [min(u,max(4,v*sag*TUR)) for u,v in zip(tavan,taban)]
    rng = random.Random(42)
    plan = [[] for _ in range(TUR)]
    # Sistematik yuvarlama. Kanun, uzunluk ve bölme gruplarında hatayı sınırla.
    sira = list(range(len(p)))
    rng.shuffle(sira)
    sira.sort(key=lambda j:(p[j]['kanun'],p[j]['boy'],p[j]['bolme'],p[j]['degisim']))
    toplam = 0.
    for j in sira:
        once = round(toplam)
        toplam += hedef[j]
        x = p[j]
        adet = round(toplam)-once
        x.update(gosterim=adet,agirlik=adet/TUR)
        for s in range(once,once+adet):
            plan[s%TUR].append(x['id'])
    for tur in plan:
        for _ in range(100):
            rng.shuffle(tur)
            if all(a!=b for a,b in zip(tur,tur[1:])):
                break
        else:
            raise ValueError('Yan yana aynı kayıt')
        if len(tur)!=len(p):
            raise ValueError('Tur boyu değişti')
    return plan


def raporla():
    veri,p = profiller()
    plan = planla(p)
    DIR.mkdir(exist_ok=True)
    yaz(DIR/'profil.csv',p)
    yaz(DIR/'egitim_agirlikli.csv',[dict(x,agirlik=z['agirlik']) for x,z in zip(veri,p)])
    yaz(DIR/'tur_plani.csv',[{'tur':i,'sira':j,'id':k} for i,t in enumerate(plan,1)
                             for j,k in enumerate(t,1)])
    def ozet(ad,g):
        n=len(g)
        return dict(grup=ad,adet=n,ham_yuzde=round(100*n/len(p),2),
            plan_yuzde=round(100*sum(x['agirlik'] for x in g)/len(p),2),
            madde=len({(x['kanun'],x['madde']) for x in g}),
            kaynak_medyan=median(x['kaynak_kelime'] for x in g),
            hedef_medyan=median(x['hedef_kelime'] for x in g),
            bolme=sum(x['bolme'] for x in g),uyari=sum(x['uyari'] for x in g),
            atesman_medyan=median(x['atesman_fark'] for x in g),
            kopya_medyan=median(x['kopya'] for x in g))
    tablo=[ozet('Tümü',p)]
    for k in ('alan','boy','degisim','bolme','uyari'):
        for v in sorted({x[k] for x in p}):
            tablo.append(ozet(f'{k} / {v}',[x for x in p if x[k]==v]))
    yaz(DIR/'dagilim.csv',tablo)
    yaz(DIR/'alan_uzunluk.csv',[ozet(f'{k} / {v}',g) for k in ALAN for v in sorted({x['boy'] for x in p})
        if (g:=[x for x in p if x['kanun']==k and x['boy']==v])])
    yaz(DIR/'yuksek_ortusme.csv',[dict(x,kopya=z['kopya'],uyari=z['uyari'])
        for x,z in zip(veri,p) if z['kopya']>=.85])
    print(tablo[0])
    for x in tablo[1:]:
        print(x['grup'],x['adet'],x['ham_yuzde'],x['plan_yuzde'])
    print('ortusme',sum(z['kopya']>=.85 for z in p))


if __name__=='__main__':
    raporla()
