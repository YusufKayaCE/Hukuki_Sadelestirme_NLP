"""python -X utf8 -B -m scripts.e5_son_kontrol"""
import json
from collections import Counter, defaultdict
from statistics import median
from math import ceil
from tokenizers import Tokenizer
from scripts.e5_incele import (D, P, ROOT, TOKEN, ONEK, AYRI, maddeler, anahtar,
    oku, sha, yaz)
from scripts.e5_doksaniki import V5, OUT as SON
from scripts.e5_bagimsiz import O
from scripts.e5_denge import ALAN, boy, sonlar
from scripts.sade_filtreler import atesman, kopya_orani, olumsuz, sayilar, kip_kaybi, terim_kaybi, kapsam_kaybi
from src.anlam_koruma import yapisal_risk

OUT = D/'hazirlik_v5'
HASH = '7d3a07f683d6ed73781e603c2a5f6c6e27fdfa512e86a5fcb02051df4813db38'


def koruma():
    val, test = [], []
    for ad in (*AYRI,'test_modern_kaynak.csv','test_modern_insan_v2_taslak.csv'):
        for x in oku(P/ad):
            if ad=='sentetik_modern_sade.csv' and x['kume']!='dogrulama':
                continue
            if ad in ('sentetik_modern_sade.csv','dogrulama_gercek.csv'):
                tur = 'val_modern' if ad.startswith('sentetik') else 'val_eski_yeni'
                val.append(dict(x,kaynak_turu=tur,prefix=ONEK))
            else:
                test.append((ad,x))
    for ad in ('form_ben.csv','form_hukukcu.csv'):
        for x in oku(P/'degerlendirme_v3'/ad):
            test.append((ad,dict(original=x['kaynak'])))
    for a in (P/'test_haric_tutulacak.txt').read_text(encoding='utf-8-sig').splitlines():
        test.append(('hariç',dict(original=a)))
    return val,test


def karsilastir(v,val,test):
    yazilar, maddelerim = defaultdict(set),defaultdict(set)
    tekrarsiz, yer, dizin, uc = {},[],defaultdict(list),[]
    bulgu = []
    def ekle(ad,x):
        for m in maddeler(x):
            maddelerim[m].add(ad)
        for alan in ('original','simplified','taslak'):
            metin = anahtar(x.get(alan,''))
            if metin:
                yazilar[metin].add(ad)
    for ad,x in test:
        ekle(ad,x)
    def bak(ad,x):
        for m in maddeler(x):
            for k in sorted(maddelerim.get(m,())):
                bulgu.append(dict(id=ad,tur='madde',diger=k,ayrinti='/'.join(m)))
        for f in ('original','simplified'):
            for k in sorted(yazilar.get(anahtar(x[f]),())):
                bulgu.append(dict(id=ad,tur='metin',diger=k,ayrinti=f))
    for j,x in enumerate(val):
        bak('VAL'+str(j),x)
    for x in val:
        ekle(x['kaynak_turu'],x)
    for x in v:
        bak(x['id'],x)
    def indeksle(m,ad,ara):
        w=m.split()
        u=set(zip(w,w[1:],w[2:]))
        if ara and u:
            say=Counter(j for h in sorted(u) for j in dizin.get(h,()))
            for j,c in say.items():
                oran=c/(len(u)+len(uc[j])-c)
                if oran>=.80:
                    bulgu.append(dict(id=ad,tur='yakın',diger=yer[j],ayrinti=round(oran,5)))
        for h in u:
            dizin[h].append(len(uc))
        yer.append(ad)
        uc.append(u)
    for m,adlar in sorted(yazilar.items()):
        indeksle(m,','.join(sorted(adlar)),False)
    for x in v:
        for f in ('original','simplified'):
            m=anahtar(x[f])
            ad=x['id']+'/'+f
            if m in tekrarsiz:
                bulgu.append(dict(id=ad,tur='tekrar',diger=tekrarsiz[m],ayrinti=f))
            tekrarsiz[m]=ad
            indeksle(m,ad,True)
    return bulgu


def puanlar():
    d={}
    for p,a,b,onek in [(D/'satir_denetimi.csv','original','son_hedef','son_'),
                        (D/'modern_380/karar_380.csv','kaynak','son',''),
                        (O/'denetim_705.csv','kaynak','sonra','son_'),
                        (SON/'denetim_92.csv','kaynak','hedef','')]:
        for x in oku(p):
            d[x['id'],x[a],x[b]]=[x[onek+k] for k in ('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk')]
    return d


def profil(v,val):
    tok=Tokenizer.from_file(str(TOKEN))
    tok.no_truncation()
    tok.no_padding()
    puan=puanlar()
    def uzunluk(x):
        return len(tok.encode(ONEK+x['original']).ids),len(tok.encode(x['simplified']).ids)
    pr=[]
    for x in v:
        i,k,m,a,b=[x[f] for f in ('id','kanun','madde','original','simplified')]
        if not (a.strip() and b.strip() and m and k in ALAN and x['prefix']==ONEK and x['kume']=='egitim'):
            raise ValueError(i)
        g,h=uzunluk(x)
        n,t=len(a.split()),len(b.split())
        p,q,c,d=map(float,puan[i,a,b])
        if not all(0<=z<=1 for z in (p,q,c,d)):
            raise ValueError(i)
        risk=[ad for ad,fn in [('kip',kip_kaybi),('terim',terim_kaybi),('kapsam',kapsam_kaybi),('yapı',yapisal_risk)] if fn(a,b)]
        if sayilar(a)!=sayilar(b): risk.append('sayı')
        if olumsuz(a)!=olumsuz(b): risk.append('olumsuzluk')
        if min(p,q)<.25 or max(c,d)>=.15: risk.append('NLI')
        pr.append(dict(id=i,kanun=k,madde=m,alan=ALAN[k],kaynak=x['source'],boy=boy(n),
            kelime=n,hedef=t,girdi=g,cikti=h,bolme=int(sonlar(b)>sonlar(a)),
            islem='kısalma' if t<=.9*n else 'uzama' if t>=1.1*n else 'benzer',
            atesman=round(atesman(b)-atesman(a),4),ortusme=round(kopya_orani(a,b),5),
            nli_ileri=p,nli_geri=q,celiski=max(c,d),uyari=' '.join(risk)))
    return pr,[uzunluk(x) for x in val]


def dagilim(v,pr,val,vt):
    def ozet(ad,g):
        return dict(grup=ad,n=len(g),yuzde=round(len(g)*100/len(pr),2),
            madde=len({(r['kanun'],r['madde']) for r in g}),
            kaynak_medyan=median(r['kelime'] for r in g),hedef_medyan=median(r['hedef'] for r in g),
            uzun=sum(r['kelime']>=40 for r in g),bolme=sum(r['bolme'] for r in g),
            kopya_medyan=round(median(r['ortusme'] for r in g),4),
            atesman_medyan=round(median(r['atesman'] for r in g),3),
            uyari=sum(bool(r['uyari']) for r in g))
    tablo=[ozet('Tümü',pr)]
    for alan in ('alan','kaynak','boy','islem','bolme'):
        for z in sorted({x[alan] for x in pr}):
            tablo.append(ozet(f'{alan} / {z}',[r for r in pr if r[alan]==z]))
    yaz(OUT/'dagilim.csv',tablo)
    say=Counter((x['kanun'],x['madde']) for x in v)
    yaz(OUT/'alan_uzunluk.csv',[dict(kanun=k,alan=ALAN[k],boy=b,
        egitim=sum(x['kanun']==k and x['boy']==b for x in pr),
        dogrulama=sum(x.get('kanun')==k and boy(len(x['original'].split()))==b for x in val))
        for k in ALAN for b in sorted({x['boy'] for x in pr})])
    def sozluk(f):
        s=[anahtar(x[f]).split() for x in v]
        return [sum(map(len,s)),len({w for y in s for w in y}),
                len({t for y in s for t in zip(y,y[1:],y[2:])})]
    uzun=[(x['girdi'],x['cikti']) for x in pr]
    def boyut(g):
        return [(median(s),sorted(s)[ceil(len(s)*.95)-1],max(s)) for s in zip(*g)]
    if max(max(r) for r in uzun+vt)>256:
        raise ValueError('Belirteç sınırı aşıldı')
    uyarilar=Counter(w for x in pr for w in x['uyari'].split())
    yaz(OUT/'inceleme.csv',[dict(r,original=x['original'],simplified=x['simplified'],
        yapi=yapisal_risk(x['original'],x['simplified']) or '')
        for x,r in zip(v,pr) if r['uyari']])
    m=tablo[0]
    lines=['E5 | Eğitim öncesi inceleme | v5','',
        f"Kaynak {len(v)} çift, {len(ALAN)} kanun ve {len(say)} farklı kanun-madde çifti.",
        f"Tek örnekli madde {sum(n==1 for n in say.values())}. Bir maddeden en çok {max(say.values())} kayıt.",
        'Tümü modern Türkçe ve sentetik hedeflidir. İki üretim grubunun ortak yanlılıkları olabilir.',
        'Alan, adet, yüzde, madde, en az 40 sözcük, cümle bölme, uyarılı kayıt']
    for r in tablo:
        if r['grup'].startswith('alan'):
            lines.append(' | '.join(str(r[k]) for k in ('grup','n','yuzde','madde','uzun','bolme','uyari')))
    lines.extend(['','Kaynak grupları, sözcük uzunluğu ve dönüşüm biçimi'])
    lines.extend(f"{r['grup']} | {r['n']} (%{r['yuzde']})" for r in tablo if '/' in r['grup'] and not r['grup'].startswith('alan'))
    lines.extend(['',f"En az 40 sözcük {m['uzun']}. Cümle sayısı artan {m['bolme']}. Bölme noktalama tabanlı bir tahmindir.",
        f"Kaynak ve hedef sözcük medyanı {m['kaynak_medyan']} ve {m['hedef_medyan']}.",
        f"Medyan Ateşman farkı {m['atesman_medyan']}, artış olmayan {sum(r['atesman']<=0 for r in pr)}.",
        f"Medyan kopya oranı {m['kopya_medyan']}, 0,85 ve üzeri {sum(r['ortusme']>=.85 for r in pr)}.",
        'Sözcük sayısı, farklı yüzey biçimi, farklı sözcük üçlüsü (kök indirgeme yok)',
        f"Kaynak {sozluk('original')} | Hedef {sozluk('simplified')}",
        'mT5 belirteçleri, önce ön ekli girdi sonra hedef (medyan, yüzde 95, en yüksek)',
        f'Eğitim {boyut(uzun)} | İlk doğrulama {boyut(vt)}. 256 sınırında kesilme yok.',
        f"Tekil uyarılı kayıt {m['uyari']}. Kategoriler örtüşebilir. {dict(uyarilar)}",
        'NLI puanları kimlik ve iki metin eşleştirilerek önceki ölçümlerden alındı.',
        'İki yönden birinde destek 0,25 altında veya çelişki 0,15 ve üzerinde ise uyarı verildi.',
        f"En yüksek çelişki {max(x['celiski'] for x in pr)}. Kurallar ve NLI hukukçu onayı sağlamaz.",
        'Olumsuzluk eki sayımı örneğin verilmesinden önce ile verilmeden önce arasında da uyarı üretir.',
        'Uyarılar kesin hata sayılmadı. Bu örnekler ayrıca ağırlıklandırılmadı.',
        '', 'Sızıntı taraması ve eğitim kararı',
        'Tüm eğitim kaynak ve hedefleri normalize edilerek birbirleriyle ve korunan metinlerle karşılaştırıldı.',
        'Koruma kapsamı modern ve eski testler, taslaklar, v3 form kaynakları, hariç listesi ve doğrulama.',
        'Kanun-madde eşleştirmesi bilgisi bulunan satırlarda yapıldı. Eğitimden korunanlara tam eşleşme yok.',
        'Yakınlık eşiği sözcük üçlüleri Jaccard ≥ 0,80. Anlamsal benzerliklerin tümü yakalanmayabilir.',
        'M0181 Reklam Konseyi ve modern doğrulamadaki Tüketici Konseyi cümleleri aynı kalıpta (0,889).',
        'Modern doğrulamayı sabit tutmak için yalnız eğitim kopyasından M0181 çıkarıldı.',
        'M0138/M0989 tekil ve çoğul, M1118/M1658 arama ve el koyma farkı taşıyor. Eğitim içinde korundu.',
        'Eski-yeni doğrulamadaki 818/96 → 6098/112 hedefi gerçek test metniyle aynı. İzleme kopyasından ayrıldı.',
        'Test dosyaları pakette yok. İlk deneyde doğal dağılım ve tek görev kullanılır. V2 ağırlıkları taşınmaz.',
        'Çalışma kopyaları 2991 eğitim, 300 modern doğrulama ve 136 eski-yeni izleme kaydı içerir.',
        'Tüketici ve iş hukuku toplam 319/2992, modern doğrulamada 61/300. Genel puan alanlara eşit ağırlık vermez.',
        'Uzun kaynakların 111/298 kadarı ticaret hukukundan. Medeni hukuk ve borçlar hukukunda modern doğrulamada 50+ sözcüklü kayıt yok.',
        'Defter modern doğrulamada kanun bazlı SARI, alanların eşit ağırlıklı ortalaması ve 40+ sözcük SARI da kaydeder.',
        'Küçük gruplardaki bu ek ölçüler model seçiminde kullanılmaz. Hedefler en az %10 kısalmış veya uzamışsa ayrı gruplandı.',
        'E5 yalnız modern sadeleştirme deneyi için uygun. Eski dil aktarımı ve gerçek kullanıcı metinlerine genelleme belirsiz.',
        'Seçim yalnız modern doğrulamada. Eski-yeni doğrulama yalnız izleme içindir. Önceki 137 satırlık skor doğrudan kıyaslanmamalı.',
        'Eğitimden sonra E3 ve E5 aynı dondurulmuş örnekler ve üretim ayarlarıyla karşılaştırılmalı.',
        'SARI, sayı, olumsuzluk, kip, kapsam ve terim kaybı ile kör hukukçu değerlendirmesi birlikte raporlanmalı.',
        'Bu çalışma model performansı ölçmez. Eğitim başlatılmadı.'])
    (OUT/'RAPOR.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')


def hazirla(v,val,b):
    # Yeni bir çakışma bulunursa önce incelenmeden paket oluşturulmaz.
    beklenen={('VAL4','metin','hariç'),('VAL4','metin','test_gercek.csv'),
        ('M0181/original','yakın','val_modern'),('M0989/original','yakın','M0138/original'),
        ('M1658/original','yakın','M1118/original')}
    if len(b)!=5 or {(x['id'],x['tur'],x['diger']) for x in b}!=beklenen:
        raise ValueError('Eşleşmeleri yeniden inceleyin')
    train=[x for x in v if x['id']!='M0181']
    cols=['original','simplified','prefix','kaynak_turu','source','kanun','madde']
    dev=[{k:x.get(k,'') for k in cols} for j,x in enumerate(val) if j!=4]
    assert val[4]['source']=='Kanun 818-6098 (md. 96 -> 112)'
    assert len(train)==2991 and Counter(x['kaynak_turu'] for x in dev)=={'val_modern':300,'val_eski_yeni':136}
    yaz(OUT/'egitim.csv',train)
    yaz(OUT/'dogrulama.csv',dev)
    yaz(OUT/'ayrilan.csv',[dict(grup=ad,original=x['original'],simplified=x['simplified'])
        for ad,x in [('M0181',next(x for x in v if x['id']=='M0181')),('VAL4',val[4])]])
    from scripts.e5_paket import paket
    paket(OUT)


def main():
    OUT.mkdir(exist_ok=True)
    if sha(V5)!=HASH:
        raise ValueError('v5 özeti değişti')
    v=oku(V5)
    assert len(v)==len({x['id'] for x in v})==2992
    val,test=koruma()
    pr,vt=profil(v,val)
    yaz(OUT/'profil.csv',pr)
    b=karsilastir(v,val,test)
    if b: yaz(OUT/'eslesmeler.csv',b)
    print(Counter(x['uyari'] for x in pr),Counter(x['tur'] for x in b),len(val))
    dagilim(v,pr,val,vt)
    hazirla(v,val,b)


if __name__=='__main__':
    main()
