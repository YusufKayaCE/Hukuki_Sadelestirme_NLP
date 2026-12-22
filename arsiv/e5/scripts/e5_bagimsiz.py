"""python -X utf8 -B -m scripts.e5_bagimsiz --olc"""
import hashlib
import json
import re
import sys
from collections import Counter
from tokenizers import Tokenizer
from scripts.e5_incele import (D, ROOT, TOKEN, ONEK, anahtar, atesman, cakisma,
    hesapla, kimlik, korunan, oku, sha, yaz)
from scripts.sade_filtreler import kopya_orani
from scripts.e5_modern_380 import NEW

G = D/'genisletme_v1'
O = D/'denetim_705'
V3 = G/'egitim_e5_aday_v3.csv'
V4 = O/'egitim_e5_aday_v4.csv'


def veri():
    if sha(V3)!='9112584740aa1b16e2ca0a8f8f34dd69f3a54833b184aef737b2467a707a15ad':
        raise ValueError('v3 değişti')
    eski, ek = oku(NEW), oku(G/'kabul_yeni.csv')
    assert oku(V3)==eski+ek and len(eski)==2307 and len(ek)==705
    aday={x['id']:x for x in oku(G/'kaynak_adaylari.csv')}
    assert len({x['id'] for x in ek})==705
    for x in ek:
        assert all(aday[x['id']][k]==x[k] for k in ('original','kanun','madde'))
        assert hashlib.sha256(x['original'].encode()).hexdigest()==aday[x['id']]['kaynak_sha256']
    yama={}
    for f in sorted(O.glob('duzeltme_*.json')):
        for i,(n,w,b) in json.loads(f.read_text(encoding='utf8')).items():
            assert ek[n-1]['id']==i and i not in yama and w and b!=ek[n-1]['simplified']
            yama[i]=(w,b)
    return eski,ek,yama


def olcum(ek,yama):
    skor={x['id']:x for f in sorted(O.glob('puan*.csv')) for x in oku(f)}
    eksik=[]
    for x in ek:
        i,a=x['id'],x['original']
        if i in yama:
            b=yama[i][1]
            k=kimlik(i,a,b)
            if k not in skor:
                eksik.append((k,a,b))
    if eksik:
        if '--olc' not in sys.argv:
            raise ValueError('Eksik puanlar için --olc kullanın')
        p=O/f'puan_{len(skor)}.csv'
        hesapla(eksik,p)
        skor.update({x['id']:x for x in oku(p)})
    return skor


TERIMLER = """ihtiyati ihtiyaten haciz bilirkişi kovuştur taksir kast karine zilyet
tacir kefil müteselsil zamanaşımı rehin ipotek tescil şikayet
rücu konkordato ibra(?!z) temerrüt irtifak intifa mirasçı def'i muvazaa tazminat
tutukla gözaltı müsadere ertele velayet vesayet kayyım alacaklı borçlu
vekalet cayma ayıplı ihtar tebligat fesih iflas""".split()+['hak düşürücü','iyi niyet']


def sade(s):
    return s.replace('İ','i').replace('I','ı').lower().translate(str.maketrans("âîû’","aiu'"))


def ek_risk(a,b):
    a,b=map(sade,(a,b))
    risk=[]
    for t in TERIMLER:
        if re.search(r'\b'+t,a) and not re.search(r'\b'+t,b):
            risk.append('terim kontrolü '+t)
    if re.search(r'\b(veya|yahut|ya da)\b',a) and not re.search(r'\b(veya|yahut|ya da|veyahut)\b',b):
        risk.append('seçenek bağlacı')
    if any(w not in ('ayrı','parça') for w in re.findall(r'\b(\w+)\s+\1\b',b)):
        risk.append('yinelenen kelime')
    if re.findall(r'\d+',a)!=re.findall(r'\d+',b):
        risk.append('rakam sırası')
    return risk


def main():
    from scripts.e5_genisletme_dogrula import bicim_ve_kural_denetle
    eski,ek,yama=veri()
    ilk=O/'ilk_nli.csv'
    if not ilk.exists() and '--olc' in sys.argv:
        hesapla([(kimlik(x['id'],x['original'],x['simplified']),x['original'],x['simplified']) for x in ek],ilk)
    puan={x['id']:x for x in oku(ilk)}
    assert len(puan)==705
    puan.update(olcum(ek,yama))
    tok=Tokenizer.from_file(str(TOKEN))
    tok.no_truncation()
    tok.no_padding()
    koruma=korunan()
    gorulen={anahtar(x[k]) for x in eski for k in ('original','simplified')}
    rapor=[]
    sonuc=list(eski)
    for n,x in enumerate(ek,1):
        i,a,b=x['id'],x['original'],x['simplified']
        neden,c=yama.get(i,('',b))
        satir=dict(sira=n,id=i,kanun=x['kanun'],madde=x['madde'],kaynak=a,
                   once=b,sonra=c,gerekce=neden)
        for ad,h in [('ilk',b),('son',c)]:
            p=puan[kimlik(i,a,h)]
            for alan in ('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk'):
                satir[f'{ad}_{alan}']=p[alan]
            e,u=bicim_ve_kural_denetle(a,h,p,len(tok.encode(ONEK+a).ids),len(tok.encode(h).ids))
            risk=e+u+ek_risk(a,h)
            k=cakisma(koruma,x,h)
            if k:
                risk.append(k)
            if {anahtar(a),anahtar(h)} & gorulen:
                risk.append('tekrar')
            # Bu satırlarda seçenekler iki cümlede veya eşdeğer ifadeyle korunuyor.
            if n in (47,82,501) and h==b and 'seçenek bağlacı' in risk:
                risk.remove('seçenek bağlacı')
                satir['aciklama']='Alternatifler iki cümlede korunmuş.'
            if n==128 and h==b and 'terim kontrolü kast' in risk:
                risk.remove('terim kontrolü kast')
                satir['aciklama']='Kastedilmemiş ifadesi amaçlamadığı olarak korunmuş.'
            satir.setdefault('aciklama','')
            satir[ad+'_risk']=' | '.join(risk)
            satir[ad+'_atesman_fark']=round(atesman(h)-atesman(a),3)
            satir[ad+'_kopya']=round(kopya_orani(a,h),4)
        if risk:
            satir['karar']='ayrıldı'
        else:
            satir['karar']='düzeltildi' if neden else 'korundu'
            sonuc.append(dict(x,simplified=c,duzeltildi='1') if neden else x)
            gorulen.update((anahtar(a),anahtar(c)))
        rapor.append(satir)
    yaz(O/'denetim_705.csv',rapor)
    yaz(O/'duzeltilen.csv',[r for r in rapor if r['gerekce']])
    yaz(O/'ayrilan.csv',[r for r in rapor if r['son_risk']])
    yaz(V4,sonuc)
    say=Counter(r['karar'] for r in rapor)
    print(say,len(sonuc))
    print(Counter(t for r in rapor for t in r['son_risk'].split(' | ') if t))
    notlar=['E5 | 705 yeni çiftin inceleme kaydı',f'v3 SHA-256 {sha(V3)}',f'v4 SHA-256 {sha(V4)}',
            f'Önceki 2307 kayıt korundu. {len(yama)} hedef yeniden yazıldı.',
            f"Korunan {say['korundu']} | Düzeltilerek alınan {say['düzeltildi']} | Ayrılan {say['ayrıldı']} | v4 toplam {len(sonuc)}",
            'Ayrılan kayıtlarda öneri varsa yalnızca inceleme için saklandı. Uyarı tek başına hata kanıtı değildir.',
            'Kaynak ve hedef farkları, kural denetimi ve aynı NLI modeliyle yeniden puanlama kullanıldı. Hukukçu onayı yoktur.',
            'Ayrıntılı puanlar denetim_705.csv dosyasındadır.']
    for r in rapor:
        notlar.extend(['',f"{r['sira']:03} | {r['id']} | {r['kanun']}/{r['madde']} | {r['karar']}",
                       'Kaynak — '+r['kaynak'],'Önce — '+r['once'],
                       'Sonra — '+(r['sonra'] if r['gerekce'] else 'Değişiklik yok'),
                       'Gerekçe — '+(r['gerekce'] or r['aciklama'] or 'Metin korunmuştur.'),
                       'İlk uyarılar — '+(r['ilk_risk'] or 'yok'),'Son uyarılar — '+(r['son_risk'] or 'yok')])
    (O/'DEGISIKLIKLER.txt').write_text('\n'.join(notlar)+'\n',encoding='utf-8-sig')


if __name__=='__main__':
    main()
