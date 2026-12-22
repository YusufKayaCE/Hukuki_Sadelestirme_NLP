"""python -X utf8 -B -m scripts.e5_inceleme_225"""
import hashlib
import json
from statistics import median
from tokenizers import Tokenizer
from scripts.e5_son_kontrol import (OUT as ESKI, V5, HASH, D, TOKEN, ONEK, sha, oku, yaz,
    koruma, karsilastir, anahtar, ALAN, sonlar)
from scripts.e5_incele import kimlik, hesapla
from scripts.e5_genisletme_dogrula import bicim_ve_kural_denetle
from scripts.sade_filtreler import atesman, kopya_orani
from scripts.e5_paket import paket

OUT = D/'inceleme_225'
DOSYA = ESKI/'inceleme.csv'
V6 = OUT/'egitim_e5_aday_v6.csv'


def veri():
    for f, h in [(V5,HASH),(DOSYA,'121c19287f4a9f558205dccb99c3870fa1a1f9d0c6de201d61ca60d704364e6d'),
                 (ESKI/'egitim.csv','afd6a574c3648f6a6020edad399ca0789c3be262617cdedb1eb29d53ffb73635'),
                 (ESKI/'dogrulama.csv','6ab5af5af46d0067594929a144596568f56ae0115209e73d0588ed4f9c4131e9')]:
        if sha(f)!=h:
            raise ValueError((f,sha(f)))
    g=oku(DOSYA)
    son=json.loads((OUT/'son_okuma.json').read_text(encoding='utf8'))
    kontrol=json.loads((OUT/'son_kontrol.json').read_text(encoding='utf8'))
    karar=json.loads((OUT/'kararlar.json').read_text(encoding='utf8'))
    if len(g)!=225 or len(karar)!=225 or set(karar)!={x['id'] for x in g}:
        raise ValueError('İnceleme listesi değişti')
    for n,x in enumerate(g,1):
        j,w,b=karar[x['id']]
        if j!=n or not w or b==x['simplified']:
            raise ValueError(x['id'])
        ikinci=son.get(str(n),b or x['simplified'])
        hedef=kontrol.get(str(n),ikinci)
        x.update(sira=n,gerekce=w,ilk_tur=b or x['simplified'],ikinci=ikinci,
                 hedef=hedef,degisti=int(hedef!=x['simplified']))
    return g


def puanla(g):
    istek=[(kimlik(x['id'],x['original'],x['hedef']),x['original'],x['hedef']) for x in g]
    puan={x['id']:x for p in sorted(OUT.glob('nli_*.csv')) for x in oku(p)}
    eksik=[t for t in istek if t[0] not in puan]
    if eksik:
        anahtarlar=''.join(i for i,a,b in eksik)
        p=OUT/('nli_'+hashlib.sha256(anahtarlar.encode()).hexdigest()[:12]+'.csv')
        hesapla(eksik,p)
        puan.update({x['id']:x for x in oku(p)})
    if not {i for i,a,b in istek} <= set(puan):
        raise ValueError('Eksik NLI ölçümü')
    return puan


def incele(g):
    tok=Tokenizer.from_file(str(TOKEN))
    tok.no_truncation()
    tok.no_padding()
    skor=puanla(g)
    rapor=[]
    for x in g:
        a,b=x['original'],x['hedef']
        p=skor[kimlik(x['id'],a,b)]
        ta,tb=len(tok.encode(ONEK+a).ids),len(tok.encode(b).ids)
        e,u=bicim_ve_kural_denetle(a,b,p,ta,tb)
        if not b.strip() or max(ta,tb)>256 or anahtar(a)==anahtar(b):
            raise ValueError(x['id'])
        r=dict(sira=x['sira'],id=x['id'],kanun=x['kanun'],madde=x['madde'],
            kaynak=a,once=x['simplified'],sonra=b,karar='düzeltildi' if x['degisti'] else 'korundu',
            ilk_tur=x['ilk_tur'],ikinci=x['ikinci'],gerekce=x['gerekce'],ilk_uyari=x['uyari'],ilk_yapi=x['yapi'],ilk_ileri=x['nli_ileri'],
            ilk_geri=x['nli_geri'],ilk_celiski=x['celiski'],ilk_atesman=x['atesman'],
            ilk_kopya=x['ortusme'],son_kural=' | '.join(e),son_uyari=' | '.join(u),
            girdi=ta,cikti=tb,atesman=round(atesman(b)-atesman(a),4),kopya=round(kopya_orani(a,b),5),
            **{k:v for k,v in p.items() if k!='id'})
        rapor.append(r)
        if x['degisti'] and (e or u):
            print(x['sira'],e,u,p['kaynak_hedef'],p['hedef_kaynak'],r['atesman'])
    return rapor


def uygula(v,rapor):
    sonuc=[]
    d={r['id']:r for r in rapor}
    for x in v:
        r=d.get(x['id'])
        if r:
            if (x['original'],x['simplified'],x['kanun'],x['madde'])!=(r['kaynak'],r['once'],r['kanun'],r['madde']):
                raise ValueError(x['id'])
            if r['karar']=='düzeltildi':
                x=dict(x,simplified=r['sonra'],duzeltildi='1')
        sonuc.append(x)
    return sonuc


def dagilim(v):
    satir=[]
    for k in ['',*ALAN]:
        g=[x for x in v if not k or x['kanun']==k]
        fark=[atesman(x['simplified'])-atesman(x['original']) for x in g]
        satir.append(dict(alan=ALAN.get(k,'Tümü'),adet=len(g),
            orani=round(len(g)*100/len(v),2),madde=len({(x['kanun'],x['madde']) for x in g}),
            uzun=sum(len(x['original'].split())>=40 for x in g),
            bolme=sum(sonlar(x['simplified'])>sonlar(x['original']) for x in g),
            medyan_atesman=round(median(fark),3),artis_yok=sum(z<=0 for z in fark),
            medyan_kopya=round(median(kopya_orani(x['original'],x['simplified']) for x in g),4)))
    return satir


def main():
    g=veri()
    rapor=incele(g)
    tam=uygula(oku(V5),rapor)
    train=uygula(oku(ESKI/'egitim.csv'),rapor)
    val=oku(ESKI/'dogrulama.csv')
    if len(tam)!=2992 or train!=[x for x in tam if x['id']!='M0181']:
        raise ValueError('Ayrım değişti')
    if not {x['id'] for x in g} <= {x['id'] for x in train}:
        raise ValueError('Eksik inceleme')
    es=karsilastir(train,val,koruma()[1])
    if any(r['tur']!='yakın' or (r['id'],r['diger']) not in {
        ('M0989/original','M0138/original'),('M1658/original','M1118/original')} for r in es):
        raise ValueError(es)
    degisen=[r for r in rapor if r['karar']=='düzeltildi']
    yaz(V6,tam)
    yaz(OUT/'egitim.csv',train)
    (OUT/'dogrulama.csv').write_bytes((ESKI/'dogrulama.csv').read_bytes())
    yaz(OUT/'denetim_225.csv',rapor)
    yaz(OUT/'duzeltilen.csv',degisen)
    yaz(OUT/'dagilim.csv',dagilim(train))
    yaz(OUT/'eslesmeler.csv',es)
    nli=[r for r in rapor if min(float(r['kaynak_hedef']),float(r['hedef_kaynak']))<.25
         or max(float(r['celiski_kh']),float(r['celiski_hk']))>=.15]
    satir=['E5 | 225 uyarılı çiftin kaynak-hedef incelemesi',
        f'İlk dosya 2992 çift, SHA-256 {HASH}',f'v6 adayı 2992 çift, SHA-256 {sha(V6)}',
        f"Colab eğitimi 2991 çift, SHA-256 {sha(OUT/'egitim.csv')}",
        f'{len(degisen)} hedef değişti. {225-len(degisen)} hedef gerekçesiyle korundu.',
        'Bütün kaynaklar, sıra ve kimlikler korundu. Değişenlerde duzeltildi alanı 1 yapıldı.',
        'M0181 önceki kararla yalnız eğitim kopyasının dışında. Doğrulama 300 modern ve 136 eski-yeni.',
        'Eğitim ile korunan kümelerde tam metin, madde veya 0,80 ve üzeri sözcük üçlüsü Jaccard eşleşmesi yok.',
        'İki eski eğitim içi yakın çift korundu. Test örnekleri eğitim paketine konmadı.',
        'Her kaynak ve hedef birlikte okundu. İnceleme kaynak cümleyle sınırlı, hukukçu doğrulaması değildir.',
        'Karar kaynakla karşılaştırmaya dayanır. Otomatik uyarılar tek başına ret gerekçesi yapılmadı.',
        f'Çift yönlü NLI yeniden ölçüldü. {len(nli)} kayıtta destek 0,25 altında veya çelişki 0,15 ve üzerinde.',
        f"Bunların {sum(r['karar']=='düzeltildi' for r in nli)} tanesi düzenlenen hedeflerdir.",
        'Ek kurallar önceki genişletme betiğinden gelir. Uyarı kapsamı ilk taramadan daha geniştir.',
        'dagilim.csv eğitim kopyasını özetler. Eğitim başlatılmadı.']
    print(*satir[3:4],*satir[9:11])
    (OUT/'RAPOR.txt').write_text('\n'.join(satir)+'\n',encoding='utf-8-sig')
    for r in rapor:
        satir.extend(['',f"{r['sira']:03} | {r['id']} | {r['kanun']}/{r['madde']} | {r['karar']}",
            'İlk uyarı — '+r['ilk_uyari']+' '+r['ilk_yapi'],'Kaynak — '+r['kaynak'],
            'Önce — '+r['once'],'İlk öneri — '+r['ilk_tur'],'İkinci okuma — '+r['ikinci'],
            'Sonra — '+r['sonra'],'Gerekçe — '+r['gerekce'],
            'Kural bulgusu — '+(r['son_kural'] or 'yok'),'Ek uyarı — '+(r['son_uyari'] or 'yok'),
            f"NLI ileri / geri {r['ilk_ileri']} / {r['ilk_geri']} → {r['kaynak_hedef']} / {r['hedef_kaynak']}",
            f"Çelişki ileri / geri {r['celiski_kh']} / {r['celiski_hk']} | Ateşman farkı {r['atesman']} | Kopya {r['kopya']}"])
    (OUT/'DEGISIKLIKLER.txt').write_text('\n'.join(satir)+'\n',encoding='utf-8-sig')
    paket(OUT)


if __name__=='__main__':
    main()

