"""python -X utf8 -B -m scripts.e5_incele [--olc]

Sabit kaynaklara dokunmadan hedef yamalarını ve karar kaydını üretir.
--olc yalnızca yeni hedeflere ait eksik ölçümleri yerel CPU'da yapar.
"""
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from scripts.e5_ciftler import D, P, ROOT, NLI, REV, MODEL, havuz, hesapla, oku, sha
from scripts.sade_filtreler import (sayilar, olumsuz, terim_kaybi, kip_kaybi,
                                    kapsam_kaybi, atesman)
from scripts.v3_risk_deneyi import normal, uyarilar
from src.anlam_koruma import yapisal_risk

AYRI = ('test_modern_insan.csv', 'test_modern_insan_v2.csv',
        'test_modern_kaynak_v2.csv', 'test_modern_kaynak_v3.csv',
        'test_gercek.csv', 'test_eski_yeni_v2.csv', 'dogrulama_gercek.csv',
        'sentetik_modern_sade.csv')
YAMA = D / 'duzeltmeler.json'
EK = D / 'nli_ek.csv'
SON = D / 'nli_duzeltilmis.csv'
TOKEN = ROOT / 'hukuki_model_e3/tokenizer.json'
ONEK = 'sadeleştir: '
ESKI = re.compile(r'Kanun (\d+)-(\d+) \(md\. (\d+) -> (\d+)\)')


def anahtar(s):
    return ' '.join(re.findall(r'\w+', normal(s)))


def maddeler(x):
    match = ESKI.fullmatch(x.get('source', ''))
    if match:
        a, b, c, d = match.groups()
        return {(a, c), (b, d)}
    if x.get('kanun') and x.get('madde'):
        return {(x['kanun'], x['madde'])}
    return set()


def korunan():
    kelime, madde = defaultdict(set), defaultdict(set)
    for ad in AYRI:
        for x in oku(P / ad):
            if ad == 'sentetik_modern_sade.csv' and x['kume'] != 'dogrulama':
                continue
            for alan in ('original', 'simplified'):
                if x.get(alan):
                    kelime[anahtar(x[alan])].add(ad)
            for k in maddeler(x):
                madde[k].add(ad)
    return kelime, madde


def cakisma(koruma, x, yeni):
    kelime, madde = koruma
    sonuc = set()
    for k in maddeler(x):
        sonuc.update(f'{ad} madde {k[0]}/{k[1]}' for ad in madde.get(k, ()))
    for s in (x['original'], x['simplified'], yeni):
        sonuc.update(f'{ad} metin' for ad in kelime.get(anahtar(s), ()))
    return ' | '.join(sorted(sonuc))


def duzelt(eski, yama):
    sonuc = eski
    if isinstance(yama, list):
        for once, sonra in yama:
            if not once or sonuc.count(once) != 1:
                raise ValueError(f'Benzersiz eşleşme yok: {once}')
            sonuc = sonuc.replace(once, sonra)
    else:
        sonuc = yama
    if not sonuc.strip() or sonuc == eski or not sonuc.endswith('.'):
        raise ValueError(f'Geçersiz düzeltme: {sonuc}')
    return sonuc


def kimlik(i, a, b):
    return i + '-' + hashlib.sha256((a + '\0' + b).encode()).hexdigest()


def skorlar(rows, hedef, olc):
    kayit = oku(NLI) + oku(EK)
    if [x['id'] for x in kayit] != list(rows):
        raise ValueError('Eksik, sırasız veya yinelenen NLI kaydı')
    once = {x['id']: x for x in kayit}
    ana = {i: kimlik(i, rows[i]['original'], b) for i, b in hedef.items()}
    veri = {x['id']: x for x in oku(SON)} if SON.exists() else {}
    eksik = [(k, rows[i]['original'], hedef[i]) for i, k in ana.items() if k not in veri]
    if eksik:
        if not olc:
            raise ValueError('Yeni hedef ölçümü gerekiyor. --olc ile çalıştırın.')
        import tempfile
        with tempfile.TemporaryDirectory(dir=D) as klasor:
            tmp = Path(klasor) / 'yeni.csv'
            hesapla(eksik, tmp)
            veri.update({x['id']: x for x in oku(tmp)})
            yaz(tmp, [veri[k] for k in ana.values()])
            tmp.replace(SON)
    return once, {i: veri[k] for i, k in ana.items()}


def yaz(path, liste):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(liste[0]))
        w.writeheader()
        w.writerows(liste)


def denetle(a, b, skor):
    u = []
    if not b.endswith(('.', '!', '?')):
        u.append('eksik son veya başlık')
    if a.count('(') > a.count(')') or re.search(r'\(\d+\)', a):
        u.append('kaynak biçimi veya birleşik fıkra')
    if re.search(r'\. +\d+ +\(\d+\)', a):
        u.append('araya giren sayı')
    if not .65 <= len(b.split()) / max(1, len(a.split())) <= 1.45:
        u.append('uzunluk oranı')
    if anahtar(a) == anahtar(b):
        u.append('aynı metin')
    if sayilar(a) != sayilar(b):
        u.append('sayı')
    if olumsuz(a) != olumsuz(b):
        u.append('olumsuzluk')
    for ad, fn in (('terim', terim_kaybi), ('kip', kip_kaybi), ('kapsam', kapsam_kaybi)):
        if fn(a, b):
            u.append(ad)
    risk = yapisal_risk(a, b)
    if risk:
        u.append(risk)
    u.extend(uyarilar(a, b))
    if not skor['kaynak_hedef']:
        u.append('NLI ölçülemedi')
    else:
        p, q, c, d = [float(skor[k]) for k in ('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk')]
        if not all(math.isfinite(z) and 0 <= z <= 1 for z in (p, q, c, d)):
            raise ValueError('NLI değeri geçersiz')
        if p < .25:
            u.append('NLI ekleme riski')
        if q < .25:
            u.append('NLI kayıp riski')
        if max(c, d) >= .15:
            u.append('NLI çelişki riski')
    return u


def hazirla(olc=False):
    rows = havuz()
    yamalar = json.loads(YAMA.read_text(encoding='utf-8'))
    hedef = {i: duzelt(rows[i]['simplified'], y) for i, (_, y) in yamalar.items()}
    once, sonra = skorlar(rows, hedef, olc)
    return rows, yamalar, hedef, once, sonra


def incele(olc=False):
    from tokenizers import Tokenizer
    rows, yamalar, hedef, once, sonra = hazirla(olc)
    koruma = korunan()
    if sha(TOKEN) != '8cf2a14a94ce0311130a99a8664ee11c6d8c1d313d53f29c6b06f8fddfa5638a':
        raise ValueError('E3 tokenizer değişmiş')
    tok = Tokenizer.from_file(str(TOKEN))
    tok.no_padding()
    tok.no_truncation()
    aday, rapor = [], []
    kullanilan = {}
    for i, x in rows.items():
        a, b = x['original'], x['simplified']
        yeni = hedef.get(i, b)
        eski = denetle(a, b, once[i])
        skor = sonra.get(i, once[i])
        risk = denetle(a, yeni, skor) if i in hedef else eski.copy()
        s, t = [len(e.ids) for e in tok.encode_batch([ONEK + a, yeni])]
        if max(s, t) > 256:
            risk.append('256 belirteç sınırı')
        kazanc = atesman(yeni) - atesman(a)
        if kazanc <= 0:
            risk.append('okunabilirlik artmadı')
        kayip = [w for w in ('tebliğ', 'tebligat', 'tescil', 'temerrü', 'müdafi',
                             'feragat', 'rücu', 'muaccel', 'zamanaşım', 'müteselsil',
                             'şerh', 'kıyas', 'kötüniyet', 'iyiniyet', 'taşınır',
                             'tefhim', 'hamil', 'mülkiyet')
                 if w in normal(a) and w not in normal(yeni)]
        if kayip:
            risk.append('terim incelemesi ' + ', '.join(kayip))
        dis = cakisma(koruma, x, yeni)
        ana = anahtar(a), anahtar(yeni)
        tekrar = sorted({kullanilan[k] for k in ana if k in kullanilan})
        if dis:
            durum = 'korunan_kume'
        elif tekrar:
            durum = 'tekrar'
        elif not i.startswith('M'):
            durum = 'tarihi_inceleme'
        elif risk:
            durum = 'modern_inceleme'
        else:
            durum = 'aday'
            kullanilan.update({k:i for k in ana})
            aday.append(dict(id=i, original=a, simplified=yeni, prefix=ONEK,
                             kanun=x['kanun'], madde=x['madde'], kume='egitim',
                             source=x['source'], kaynak_turu=x['kaynak_turu'],
                             duzeltildi=int(i in hedef)))
        kayit = dict(id=i, durum=durum, e3=int(x['e3']), duzeltildi=int(i in hedef),
                     gerekce=yamalar[i][0] if i in hedef else '',
                     cakisma=dis, tekrar=' '.join(tekrar), once_uyari=' | '.join(eski),
                     son_uyari=' | '.join(risk), original=a, onceki_hedef=b, son_hedef=yeni,
                     kaynak_token=s, hedef_token=t, okunabilirlik_farki=round(kazanc, 4),
                     yerler=' | '.join(x['yerler']), source=x['source'], kanun=x['kanun'], madde=x['madde'])
        for yon, puan in [('ilk', once[i]), ('son', skor)]:
            kayit.update({yon+'_'+k:v for k,v in puan.items() if k != 'id'})
        rapor.append(kayit)
    return rapor, aday


def dokum(rapor, aday):
    say = Counter(x['durum'] for x in rapor)
    degisen = [x for x in rapor if x['duzeltildi']]
    koru = [x for x in rapor if x['durum'] != 'aday']
    yaz(D/'egitim_e5_aday.csv', aday)
    yaz(D/'satir_denetimi.csv', rapor)
    yaz(D/'inceleme.csv', koru)
    ozet = [
        'E5 ÖNCESİ VERİ İNCELEMESİ  |  18 Aralık 2026',
        '',
        f'{len(rapor)} farklı kaynak ve hedef çifti. E3 eğitiminde {sum(x["e3"] for x in rapor)} çift vardı.',
        f'{sum(x["id"].startswith("M") for x in rapor)} modern çift, '
        f'{sum(not x["id"].startswith("M") for x in rapor)} eski ve yeni kanun eşleştirmesi.',
        f'{len(degisen)} hedef yeniden yazıldı. Bunların {sum(x["duzeltildi"] for x in aday)} tanesi eğitim adayına girdi.',
        f'{len(aday)} eğitim adayı. Diğer {len(koru)} çift ayrı tutuldu.',
        f'Öncelik sırasıyla {say["korunan_kume"]} test veya doğrulama çakışması, '
        f'{say["tekrar"]} adayla metin eşleşmesi, {say["tarihi_inceleme"]} tarihî çift, {say["modern_inceleme"]} modern inceleme.',
        '',
        'YÖNTEM VE SINIRLAR',
        'Her çift yerel kurallardan ve iki yönlü dil modeli kontrolünden geçti.',
        'Seçilen riskli çiftler ayrıca metin üzerinden incelendi. Bu bir hukukçu onayı değildir.',
        'Her değişiklik hata sayılmaz. Terim, dil bilgisi ve açıklık iyileştirmeleri de vardır.',
        'Sayı, olumsuzluk, terim, kip, kapsam, rol, süre, istisna, bent, biçim ve uzunluk tarandı.',
        'NLI modeli her iki yönde çıkarım için 0,25 altını ve çelişki için 0,15 ve üstünü işaretler.',
        'Bu eşikler ihtiyati seçimlerdir. Puan hukuki doğruluk olasılığı değildir.',
        'Kaynak → hedef yönü eklemeyi, ters yön eksiltmeyi yakalamaya yardımcı olur.',
        'İlk ve son uyarılar aynı temel kontrolleri içerir. Son sütunda ayrıca terim listesi',
        've E3 belirteç sınırı uygulanır. Ateşman puanı artmayan çiftler ayrı tutuldu.',
        'Tekrar, kaynağın veya hedefin önceki bir adayın herhangi bir tarafıyla aynı olmasıdır.',
        'Bu durum aynı metni kullanan farklı görevlerde de görülebilir.',
        'Tarihî eşleştirmelerde anlam değişebilir. Düzeltilenler de tarihî kaynağı anlatır.',
        'Bu grubun tamamı ayrıca onaylanana kadar eğitim adayı dışında tutuldu.',
        'Aynı maddeler ile normalleştirilmiş kaynak ve hedef eşleşmeleri korumaya alındı.',
        'Madde bilgisi olmayan kayıtlarda yalnız metin karşılaştırıldı. Yakın anlamlı sızıntı kalabilir.',
        'Kayıt numarası CSV başlığını 1 sayar. Aynı çiftin tüm kaynakları yerler alanındadır.',
        'M modern, K birinci eski-yeni dosyası, V ikinci eski-yeni dosyası üzerinden verilen kimliktir.',
        'Orijinal dosyalar ve modeller değiştirilmedi. Eğitim başlatılmadı.',
        '',
        'DOSYALAR VE YENİDEN ÜRETİM',
        'egitim_e5_aday.csv yalnız adayları, inceleme.csv geri kalanları içerir.',
        'satir_denetimi.csv tüm kararları, metinleri ve puanları içerir.',
        'duzeltmeler.json hedef değişikliklerini ve gerekçelerini saklar.',
        'python -X utf8 -B -m scripts.e5_incele',
        'Yeni hedeflerin puanlanması gerekirse komuta --olc eklenir.',
        'nli.csv ve nli_ek.csv kayıtlıdır. İlk kez boş dizinde üretim için sırasıyla',
        'python -X utf8 -B scripts/e5_ciftler.py',
        'python -X utf8 -B scripts/e5_ciftler.py --ek',
        'Yerel ölçüm için onnxruntime, numpy ve tokenizers kullanıldı.',
        'https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/' + REV,
        'Önbellekte tokenizer.json, config.json ve onnx/model_quantized.onnx son dosya adıyla tutuldu.',
        str(MODEL), '',
        'HEDEF DEĞİŞİKLİKLERİ',
    ]
    for x in degisen:
        ozet.extend(['', f'{x["id"]}  |  {x["durum"]}  |  {x["yerler"]}',
                     'Gerekçe   ' + x['gerekce'], 'Kaynak    ' + x['original'],
                     'Önce      ' + x['onceki_hedef'], 'Sonra     ' + x['son_hedef'],
                     'Kontrol   ' + (' / '.join(z for z in (x['cakisma'], x['tekrar'], x['son_uyari']) if z)
                                      or 'Ek uyarı yok')])
    ozet.extend(['', 'ADAY DIŞINDA KALAN KAYITLAR', ''])
    for x in koru:
        ozet.append('  |  '.join(z for z in [x['id'], x['durum'], x['cakisma'], x['tekrar'], x['son_uyari']] if z))
    (D/'DEGISIKLIKLER.txt').write_text('\n'.join(ozet)+'\n', encoding='utf-8-sig')
    dosyalar = [P/ad for ad in (*AYRI, 'egitim_gercek.csv', 'egitim_gercek_v2.csv')]
    dosyalar += [NLI, EK, SON, YAMA, TOKEN, D/'DEGISIKLIKLER.txt', D/'egitim_e5_aday.csv',
                 D/'inceleme.csv', D/'satir_denetimi.csv', ROOT/'scripts/e5_ciftler.py',
                 ROOT/'scripts/e5_incele.py', ROOT/'hukuki_model_e3/egitim_bilgisi.json']
    meta = dict(durum=say, degisen=Counter(x['durum'] for x in degisen), rev=REV,
                sha256={f.relative_to(ROOT).as_posix():sha(f) for f in dosyalar})
    (D/'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('\n'.join(ozet[:7]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--olc', action='store_true')
    dokum(*incele(ap.parse_args().olc))
