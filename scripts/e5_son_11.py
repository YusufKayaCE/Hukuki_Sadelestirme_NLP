"""python -X utf8 -B -m scripts.e5_son_11"""
import json
from scripts.e5_inceleme_225 import (OUT as OLD,V6,D,oku,yaz,sha,kimlik,hesapla,
    dagilim,koruma,karsilastir,paket,TOKEN,ONEK,Tokenizer,bicim_ve_kural_denetle,atesman,kopya_orani)

OUT=D/'son_11'
V7=OUT/'egitim_e5_aday_v7.csv'


def olc():
    g=oku(OLD/'nli_kalan_11.csv')
    oneriler=json.loads((OUT/'oneriler.json').read_text(encoding='utf8'))
    assert len(g)==len(oneriler)==11 and {x['sira'] for x in g}==set(oneriler)
    tok=Tokenizer.from_file(str(TOKEN))
    tok.no_truncation()
    tok.no_padding()
    satir=[]
    for j in range(1,max(map(len,oneriler.values()))):
        aday=[(x,oneriler[x['sira']][j]) for x in g if len(oneriler[x['sira']])>j]
        path=OUT/f'nli_{j}.csv'
        if not path.exists():
            hesapla([(kimlik(x['id'],x['kaynak'],b),x['kaynak'],b) for x,b in aday],path)
        puan={p['id']:p for p in oku(path)}
        for x,b in aday:
            i,a=x['id'],x['kaynak']
            p=puan[kimlik(i,a,b)]
            e,u=bicim_ve_kural_denetle(a,b,p,len(tok.encode(ONEK+a).ids),len(tok.encode(b).ids))
            w=oneriler[x['sira']][0]
            r=dict(sira=x['sira'],id=i,tur=j,kaynak=a,once=x['sonra'],oneri=b,gerekce=w,
                ilk_uyari=x['son_uyari'],uyari=' | '.join(e+u),atesman=round(atesman(b)-atesman(a),3),
                kopya=round(kopya_orani(a,b),4),**{k:v for k,v in p.items() if k!='id'})
            satir.append(r)
            print(x['sira'],j,r['uyari'],r['atesman'],r['kopya'],p['kaynak_hedef'],p['hedef_kaynak'])
    return satir


def main():
    t=olc()
    s={r['id']:r for r in t}
    for r in t:
        if not r['uyari']:
            s[r['id']]=r
    v=oku(V6)
    assert sha(V6)=='b6799dee069941a31cf21dc9ec7ef7812dd89314b8cbc04ca3512d0debc0cb8c'
    assert oku(OLD/'egitim.csv')==[x for x in v if x['id']!='M0181']
    yeni=[]
    for x in v:
        r=s.get(x['id'])
        if r:
            assert (x['original'],x['simplified'])==(r['kaynak'],r['once'])
            if r['uyari']:
                continue
            x=dict(x,simplified=r['oneri'],duzeltildi='1')
        yeni.append(x)
    kabul=[r for r in s.values() if not r['uyari']]
    ayrilan=[r for r in s.values() if r['uyari']]
    train=[x for x in yeni if x['id']!='M0181']
    assert len(train)==2991-len(ayrilan)
    dev=OLD/'dogrulama.csv'
    es=karsilastir(train,oku(dev),koruma()[1])
    assert {(x['tur'],x['id'],x['diger']) for x in es}=={
        ('yakın','M0989/original','M0138/original'),('yakın','M1658/original','M1118/original')}
    yaz(V7,yeni)
    yaz(OUT/'egitim.csv',train)
    (OUT/'dogrulama.csv').write_bytes(dev.read_bytes())
    yaz(OUT/'dagilim.csv',dagilim(train))
    yaz(OUT/'denemeler.csv',t)
    yaz(OUT/'duzeltilen.csv',kabul)
    if ayrilan:
        yaz(OUT/'ayrilan.csv',ayrilan)
    lines=['E5 | Son 11 kaydın denetimi',
        f'{len(kabul)} düzeltme kabul edildi. {len(ayrilan)} çift eğitimden çıkarıldı.',
        f'v7 adayı {len(yeni)} kayıt. Eğitim {len(train)} kayıt. M0181 önceki kararla eğitim dışında.',
        'Doğrulama değişmedi. Modern 300, eski-yeni 136. Eğitim başlatılmadı.',
        'Kaynakla karşılaştırma ve proje filtreleri birlikte kullanıldı. Hukukçu doğrulaması yapılmadı.',
        'İki yönde destek en az 0,25 ve çelişki 0,15 altında olmalı. Kural ve okunabilirlik uyarıları da incelendi.',
        'Ayrılan öneriler hata kanıtı sayılmadı. Eski hedefleri de eğitimde tutulmadı.',
        f'v6 {sha(V6)}',f'v7 {sha(V7)}',f"Eğitim {sha(OUT/'egitim.csv')}"]
    print(lines[:3])
    (OUT/'RAPOR.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    for i,r in s.items():
        lines.extend(['',i+' | '+r['sira']+' | '+('çıkarıldı' if r['uyari'] else 'düzeltildi'),
            'Kaynak — '+r['kaynak'],'Eski hedef — '+r['once'],'İlk uyarı — '+r['ilk_uyari'],
            'İnceleme — '+r['gerekce']])
        for z in t:
            if z['id']==i:
                lines.extend([f"Tur {z['tur']} — {z['oneri']}",'Uyarı — '+(z['uyari'] or 'yok'),
                    f"NLI ileri/geri {z['kaynak_hedef']} / {z['hedef_kaynak']} | Çelişki {z['celiski_kh']} / {z['celiski_hk']} | Ateşman farkı {z['atesman']} | Kopya {z['kopya']}"])
        lines.append('Eğitime alınan hedef — '+('yok' if r['uyari'] else r['oneri']))
    (OUT/'DEGISIKLIKLER.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    paket(OUT,len(train))


if __name__=='__main__':
    main()
