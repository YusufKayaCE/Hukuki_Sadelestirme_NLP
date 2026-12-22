"""python -X utf8 -B -m scripts.e5_modern_380"""
import json
from collections import Counter
from tokenizers import Tokenizer
from scripts.e5_incele import (D, ROOT, TOKEN, ONEK, anahtar, atesman, cakisma,
                               denetle, havuz, kimlik, korunan, oku, sha, yaz)

OUT = D / 'modern_380'
BASE = D / 'egitim_e5_aday.csv'
NEW = OUT / 'egitim_e5_aday_v2.csv'


def uret():
    manifest = json.loads((D/'manifest.json').read_text(encoding='utf8'))
    for p in (BASE, D/'inceleme.csv', TOKEN):
        if sha(p) != manifest['sha256'][p.relative_to(ROOT).as_posix()]:
            raise ValueError(p)
    rows, koruma = havuz(), korunan()
    kaynak = [x for x in oku(D/'inceleme.csv') if x['durum']=='modern_inceleme']
    karar = json.loads((OUT/'kararlar.json').read_text(encoding='utf8'))
    assert len(kaynak)==len(karar)==380
    olcum = {s['id']:s for f in sorted(OUT.glob('nli*.csv')) for s in oku(f)}
    tok = Tokenizer.from_file(str(TOKEN))
    tok.no_padding()
    tok.no_truncation()
    ana = oku(BASE)
    gorulen = {anahtar(x[k]):x['id'] for x in ana for k in ('original','simplified')}
    log, ek = [], []
    for x in kaynak:
        i, a, b = x['id'], x['original'], x['son_hedef']
        neden, yeni = karar[str(int(i[1:]))]
        y = yeni if len(yeni)>1 else b
        if y!=b:
            skor = olcum[kimlik(i,a,y)]
        else:
            skor = {k[4:]:v for k,v in x.items() if k.startswith('son_')}
        uyari = denetle(a,y,skor)
        puan = round(atesman(y)-atesman(a),4)
        s,t = [len(e.ids) for e in tok.encode_batch([ONEK+a,y])]
        engel = [u for u in uyari if u in ('sayı','kip','terim','kapsam','aynı metin',
                 'kaynak biçimi veya birleşik fıkra','araya giren sayı','NLI ölçülemedi',
                 'bent işaretleri, sırası veya içeriği değişti','ondalık değer değişti')]
        if yeni=='-':
            engel.append('ikinci inceleme')
        if max(s,t)>256:
            engel.append('uzunluk sınırı')
        if puan<=0:
            engel.append('Ateşman artışı yok')
        if max(float(skor['celiski_kh']),float(skor['celiski_hk']))>=.35:
            engel.append('yüksek çelişki')
        dis = cakisma(koruma,rows[i],y)
        if dis:
            engel.append(dis)
        keys = [anahtar(a),anahtar(y)]
        for k in keys:
            if k in gorulen:
                engel.append('eşleşme '+gorulen[k])
        if not engel:
            gorulen.update(dict.fromkeys(keys,i))
            ek.append(dict(id=i,original=a,simplified=y,prefix=ONEK,kanun=x['kanun'],
                madde=x['madde'],kume='egitim',source=x['source'],kaynak_turu='sentetik_modern',
                duzeltildi=str(int(y!=x['onceki_hedef']))))
        log.append(dict(id=i,karar='ayrıldı' if engel else 'eklendi',degisti=int(y!=b),
            gerekce=neden,engel=' | '.join(engel),once_uyari=x['son_uyari'],
            son_uyari=' | '.join(uyari),kaynak=a,ilk=x['onceki_hedef'],once=b,son=y,
            yer=x['yerler'],atesman_fark=puan,girdi=s,cikti=t,
            **{k:skor[k] for k in ('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk')}))
    yaz(NEW,ana+ek)
    yaz(OUT/'eklenen.csv',ek)
    yaz(OUT/'karar_380.csv',log)
    yaz(OUT/'ayrilan.csv',[x for x in log if x['engel']])
    n = Counter((x['karar'],x['degisti']) for x in log)
    notlar = ['E5 | 380 modern çiftin ikinci incelemesi | 18 Aralık 2026','',
        f'{len(ana)} önceki aday + {len(ek)} yeni kabul = {len(ana)+len(ek)} eğitim adayı.',
        f'{n["eklendi",1]} yeni düzeltme ile, {n["eklendi",0]} mevcut hedefle eklendi.',
        f'{380-len(ek)} kayıt ayrıldı. Bunların {n["ayrıldı",1]} tanesine yeni hedef önerildi.',
        'İlk, ham hedefi gösterir. Önce, önceki incelemenin son hedefidir.',
        'Son, bu turda değerlendirilen metindir. Yalnız eklendi kararları eğitime alındı.',
        'Her çiftin metin farkları incelendi. Seçilenlerde tam metin tekrar okundu.',
        'Hukukçu onayı yok. Dil modeli puanı ve biçim uyarısı tek başına hata kanıtı değildir.',
        'Bu sürümde anlamı koruduğu değerlendirilen bazı uyarılı çiftler kabul edildi.',
        'Sayı, kip, kapsam, temel terim, bent, biçim, 256 belirteç sınırı, metin ve madde',
        'çakışmaları denetlendi. Ateşman artışı olmayanlar ve herhangi bir yönde',
        'çelişki puanı 0,35 veya üstünde olanlar ayrıca ayrıldı. Eşik deneysel.',
        'Ayrıntılı skorlar karar_380.csv içinde. Önceki veri değişmedi. Eğitim başlamadı.']
    print('\n'.join(notlar[:5]))
    for z in log:
        notlar.extend(['',z['id']+' | '+z['karar']+' | '+z['yer'],
            'İnceleme  '+z['gerekce'],'Engel     '+(z['engel'] or 'Yok'),
            'Uyarılar  '+(z['son_uyari'] or 'Yok'),'Kaynak    '+z['kaynak'],
            'İlk       '+z['ilk'],'Önce      '+z['once'],'Son       '+z['son']])
    (OUT/'DEGISIKLIKLER.txt').write_text('\n'.join(notlar)+'\n',encoding='utf-8-sig')
    dosya = [BASE,D/'inceleme.csv',ROOT/'scripts/e5_modern_380.py']+sorted(
        f for f in OUT.iterdir() if f.is_file() and f.name!='manifest.json')
    (OUT/'manifest.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p)
        for p in dosya},indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':
    uret()
