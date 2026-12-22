"""python -X utf8 -B -m scripts.e5_son_84"""
import json
from scripts.e5_inceleme_225 import (OUT as OLD,V6,D,oku,yaz,sha,kimlik,hesapla,
    dagilim,koruma,karsilastir,paket,TOKEN,ONEK,Tokenizer,bicim_ve_kural_denetle,atesman,kopya_orani)

from scripts.e5_son_11 import V7,OUT as YEDI
OUT=D/'son_84'
V8=OUT/'egitim_e5_aday_v8.csv'


def grup():
    g=[x for x in oku(OLD/'denetim_225.csv') if x['karar']=='korundu' and 'NLI' in x['son_uyari']]
    assert len(g)==84
    return g


def olc(tur=None):
    g=grup()
    tok=Tokenizer.from_file(str(TOKEN))
    tok.no_truncation()
    tok.no_padding()
    satir=[]
    for f in sorted(OUT.glob('tur_*.json')):
        j=int(f.stem.split('_')[1])
        if tur and tur!=j:
            continue
        d=json.loads(f.read_text(encoding='utf8'))
        aday=[(x,d[x['sira']]) for x in g if x['sira'] in d]
        assert len(aday)==len(d)
        path=OUT/f'nli_{j}.csv'
        if not path.exists():
            hesapla([(kimlik(x['id'],x['kaynak'],b),x['kaynak'],b) for x,b in aday],path)
        puan={p['id']:p for p in oku(path)}
        for x,b in aday:
            i,a=x['id'],x['kaynak']
            p=puan[kimlik(i,a,b)]
            e,u=bicim_ve_kural_denetle(a,b,p,len(tok.encode(ONEK+a).ids),len(tok.encode(b).ids))
            if j==1 and x['sira']=='47':
                e.append('Hesaplama işi doğrudan sigortacıya yüklenmiş')
            if j==2 and x['sira']=='149':
                e.append('Değiştirilecek hükümlerin kapsamı ve görüşü alan merci belirsiz')
            if j==3 and x['sira']=='39':
                e.append('Özne ile bulunması arasında tamlayan uyumsuzluğu')
            if j==3 and x['sira']=='112':
                e.append('Dava ve bildirim koşullarının kapsamı belirsiz')
            w=x['gerekce']
            assert b!=x['sonra'] and a!=b
            r=dict(sira=x['sira'],id=i,tur=j,kaynak=a,once=x['sonra'],oneri=b,gerekce=w,
                ilk_uyari=x['son_uyari'],uyari=' | '.join(e+u),atesman=round(atesman(b)-atesman(a),3),
                kopya=round(kopya_orani(a,b),4),**{k:v for k,v in p.items() if k!='id'})
            satir.append(r)
            if tur: print(x['sira'],r['uyari'])
    return satir


def main():
    t=olc()
    s={r['id']:r for r in t}
    for r in t:
        if not r['uyari']:
            s[r['id']]=r
    assert set(s)=={x['id'] for x in grup()}
    v=oku(V7)
    assert sha(V7)=='d08373eac1099f36a8d8d01c46794b2cbd2fc75a7abc62be1307c2dfca5d1bcc'
    assert oku(YEDI/'egitim.csv')==[x for x in v if x['id']!='M0181']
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
    assert len(train)==2988-len(ayrilan)
    dev=YEDI/'dogrulama.csv'
    es=karsilastir(train,oku(dev),koruma()[1])
    assert {(x['tur'],x['id'],x['diger']) for x in es}=={
        ('yakın','M0989/original','M0138/original'),('yakın','M1658/original','M1118/original')}
    from scripts.e5_son_kontrol import puanlar
    p=puanlar()
    for path,alan in [(OLD/'denetim_225.csv','sonra'),(YEDI/'duzeltilen.csv','oneri')]:
        for r in oku(path):
            p[r['id'],r['kaynak'],r[alan]]=[r[k] for k in ('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk')]
    for r in kabul:
        p[r['id'],r['kaynak'],r['oneri']]=[r[k] for k in ('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk')]
    audit=[]
    for x in train:
        a,b,c,d=map(float,p[x['id'],x['original'],x['simplified']])
        assert min(a,b)>=.25 and max(c,d)<.15, x['id']
        audit.append(dict(id=x['id'],ileri=a,geri=b,celiski_kh=c,celiski_hk=d))
    yaz(OUT/'egitim_nli.csv',audit)
    yaz(V8,yeni)
    yaz(OUT/'egitim.csv',train)
    (OUT/'dogrulama.csv').write_bytes(dev.read_bytes())
    yaz(OUT/'dagilim.csv',dagilim(train))
    yaz(OUT/'denemeler.csv',t)
    yaz(OUT/'duzeltilen.csv',kabul)
    if ayrilan:
        yaz(OUT/'ayrilan.csv',ayrilan)
    lines=['E5 | Son 84 kaydın denetimi',
        f'{len(kabul)} düzeltme kabul edildi. {len(ayrilan)} çift eğitimden çıkarıldı.',
        f'v8 adayı {len(yeni)} kayıt. Eğitim {len(train)} kayıt. M0181 önceki kararla eğitim dışında.',
        'Doğrulama değişmedi. Modern 300, eski-yeni 136. Eğitim başlatılmadı.',
        'Eğitimde NLI uyarısı kalan kayıt yok. Yeni öneriler ölçüldü, diğer çiftlerin kayıtlı puanları eşleştirildi.',
        'Kaynakla karşılaştırma ve proje filtreleri birlikte kullanıldı. Hukukçu doğrulaması yapılmadı.',
        'İki yönde destek en az 0,25 ve çelişki 0,15 altında olmalı. Kural ve okunabilirlik uyarıları da incelendi.',
        'Ayrılan öneriler hata kanıtı sayılmadı. Eski hedefleri de eğitimde tutulmadı.',
        f'v7 {sha(V7)}',f'v8 {sha(V8)}',f"Eğitim {sha(OUT/'egitim.csv')}"]
    print(lines[:3])
    (OUT/'RAPOR.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    for i,r in sorted(s.items(),key=lambda z:int(z[1]['sira'])):
        lines.extend(['',i+' | '+r['sira']+' | '+('çıkarıldı' if r['uyari'] else 'düzeltildi'),
            'Kaynak — '+r['kaynak'],'Eski hedef — '+r['once'],'İlk uyarı — '+r['ilk_uyari'],
            'Kaynakta denetlenen nokta (önceki not) — '+r['gerekce']])
        for z in t:
            if z['id']==i:
                lines.extend([f"Tur {z['tur']} — {z['oneri']}",'Uyarı — '+(z['uyari'] or 'yok'),
                    f"NLI ileri/geri {z['kaynak_hedef']} / {z['hedef_kaynak']} | Çelişki {z['celiski_kh']} / {z['celiski_hk']} | Ateşman farkı {z['atesman']} | Kopya {z['kopya']}"])
        lines.append('Eğitime alınan hedef — '+('yok' if r['uyari'] else r['oneri']))
    (OUT/'DEGISIKLIKLER.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    paket(OUT,len(train))


if __name__=='__main__':
    main()


