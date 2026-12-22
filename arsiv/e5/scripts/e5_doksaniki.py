"""python -X utf8 -B -m scripts.e5_doksaniki"""
import json
from tokenizers import Tokenizer
from scripts.e5_bagimsiz import O, D, V3, V4, ek_risk
from scripts.e5_incele import (TOKEN, ONEK, anahtar, atesman, cakisma,
    hesapla, kimlik, korunan, oku, sha, yaz)
from scripts.e5_genisletme_dogrula import bicim_ve_kural_denetle
from scripts.sade_filtreler import kopya_orani

OUT = D/'denetim_92'
V5 = OUT/'egitim_e5_aday_v5.csv'
AYRI = O/'ayrilan.csv'


def veri():
    if (sha(V4) != 'd0a2f0dcf2ab061d88f57cab1d5b57d997a2bf3090367b5798a0511f340c1810'
            or sha(AYRI) != '0df2db0b287f61e7b8e0a3b7ee4e99a220030738b94e76727075e0b759366df5'):
        raise ValueError('Girdi değişti')
    g = oku(AYRI)
    y = json.loads((OUT/'oneriler.json').read_text(encoding='utf8'))
    ikinci = json.loads((OUT/'ikinci_tur.json').read_text(encoding='utf8'))
    son = json.loads((OUT/'son_okuma.json').read_text(encoding='utf8'))
    assert len(g) == len(y) == len({x['id'] for x in g}) == 92
    for x in g:
        x['not'], x['ilk_tur'] = y[x['sira']]
        x['ikinci'] = ikinci.get(x['sira'],x['ilk_tur'])
        x['hedef'] = son.get(x['sira'],x['ikinci'])
        x['anahtar'] = kimlik(x['id'], x['kaynak'], x['hedef'])
    return g


def olc(g):
    p = OUT/'son_nli.csv'
    skor = {x['id']:x for x in oku(p)} if p.exists() else {}
    eksik = [(x['anahtar'],x['kaynak'],x['hedef']) for x in g if x['anahtar'] not in skor]
    if eksik:
        from hashlib import sha256
        etiket = sha256(''.join(x[0] for x in eksik).encode()).hexdigest()[:12]
        parca = OUT/f'ek_olcum_{etiket}.csv'
        if not parca.exists():
            hesapla(eksik,parca)
        skor.update({x['id']:x for x in oku(parca)})
        yaz(p,[skor[x['anahtar']] for x in g])
    return skor


def main():
    g = veri()
    skor = olc(g)
    eski = oku(V4)
    kim = {x['id']:x for x in oku(V3)[2307:]}
    gorulen = {anahtar(x[k]) for x in eski for k in ('original','simplified')}
    koruma = korunan()
    tok = Tokenizer.from_file(str(TOKEN))
    tok.no_padding()
    tok.no_truncation()
    yeni, rapor = [], []
    for x in g:
        i,n,a,b = x['id'],x['sira'],x['kaynak'],x['hedef']
        y = kim[i]
        assert y['original']==a and y['simplified']==x['once']
        p = skor[x['anahtar']]
        e,u = bicim_ve_kural_denetle(a,b,p,len(tok.encode(ONEK+a).ids),len(tok.encode(b).ids))
        risk = e + u + ek_risk(a,b)
        if n in ('11','191'):
            risk.append('editör incelemesi')
        k = cakisma(koruma,y,b)
        if k:
            risk.append(k)
        if {anahtar(a),anahtar(b)} & gorulen:
            risk.append('tekrar')
        if not risk:
            yeni.append(dict(y,simplified=b,duzeltildi='1'))
            gorulen.update((anahtar(a),anahtar(b)))
        rapor.append(dict(sira=n,id=i,kanun=y['kanun'],madde=y['madde'],kaynak=a,
            ilk=x['once'],onceki_oneri=x['sonra'],onceki_risk=x['son_risk'],
            ilk_tur=x['ilk_tur'],ikinci=x['ikinci'],hedef=b,gerekce=x['not'],karar='ayrıldı' if risk else 'eklendi',
            risk=' | '.join(risk),atesman_fark=round(atesman(b)-atesman(a),4),
            kopya=round(kopya_orani(a,b),4),**{k:v for k,v in p.items() if k!='id'}))
    kalan = [r for r in rapor if r['risk']]
    assert len(yeni)+len(kalan)==92
    yaz(OUT/'denetim_92.csv',rapor)
    yaz(OUT/'eklenen.csv',yeni)
    yaz(OUT/'ayrilan.csv',kalan)
    yaz(V5,eski+yeni)
    lines = ['E5 | Ayrılan 92 kaydın ikinci incelemesi',
        'Sıra numaraları ilk 705 çift içindeki sıradır.',
        f'v4 SHA-256 {sha(V4)}',f'v5 SHA-256 {sha(V5)}',
        f'Önceki {len(eski)} | Eklenen {len(yeni)} | Ayrılan {len(kalan)} | v5 toplam {len(eski)+len(yeni)}',
        'Her kaynak ve önceki öneri birlikte okundu. Aday kararları hukukçu onayı değildir.',
        'Önceki kalite eşikleri uygulandı. Uyarılar tek başına anlam hatası kanıtı değildir.',
        'Kabul edilmeyen öneriler eğitim verisine eklenmedi.']
    for r in rapor:
        lines.extend(['',f"{r['sira']} | {r['id']} | {r['kanun']}/{r['madde']} | {r['karar']}",
            'Kaynak — '+r['kaynak'],'İlk hedef — '+r['ilk'],'Önceki öneri — '+r['onceki_oneri'],
            'Önceki uyarı — '+r['onceki_risk'],'İlk tur — '+r['ilk_tur'],'İkinci tur — '+r['ikinci'],
            'Son öneri — '+r['hedef'],'İnceleme — '+r['gerekce'],
            'Son uyarı — '+(r['risk'] or 'yok'),
            f"Ateşman farkı {r['atesman_fark']} | Örtüşme {r['kopya']} | NLI ileri/geri {r['kaynak_hedef']} / {r['hedef_kaynak']} | Çelişki {r['celiski_kh']} / {r['celiski_hk']}"])
    (OUT/'DEGISIKLIKLER.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    print(len(yeni),len(kalan),len(eski)+len(yeni),sha(V5))
    for r in kalan:
        print(r['sira'],r['risk'])


if __name__=='__main__':
    main()
