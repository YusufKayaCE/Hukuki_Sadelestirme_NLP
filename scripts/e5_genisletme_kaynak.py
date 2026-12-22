"""E5 Türkçe hukuki metin sadeleştirme veri genişletme — kaynak tarama ve sızıntı denetimi.

Kullanım:
    python -X utf8 -B -m scripts.e5_genisletme_kaynak
"""
from collections import Counter, defaultdict
import csv
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

from tokenizers import Tokenizer

from scripts.e5_incele import AYRI, P, ROOT, TOKEN, ONEK, anahtar, korunan, maddeler, oku, yaz
from scripts.kanun_paralel_veri_indir import cumle_temizle, cumlelere_bol, maddelere_bol
from scripts.modern_cumle_havuzu import KANUNLAR, kalintilardan_ayir, kesik_kaynak
from scripts.sade_filtreler import atesman
from scripts.sade_ornekler import FEW_SHOT_MADDELERI
from scripts.v3_risk_deneyi import normal

GEN_DIR = P / 'e5_aday' / 'genisletme_v1'
V2_PATH = P / 'e5_aday' / 'modern_380' / 'egitim_e5_aday_v2.csv'
JSONL_PATH = ROOT / 'data' / 'external' / 'kanunlar' / 'turkish_legislation_cleaned.jsonl'
ERISIM_TARIHI = '2026-12-18'

_YURURLUK_RE = re.compile(
    r'\b(?:yürürlüğe girer|yürütür|ilgili kanunlara işlenmiştir|yönetmelik\w*|yürürlük tarihinden)',
    re.I,
)
_MULGA_BAS_RE = re.compile(r'^(?:\(?\s*mülga|değişik:|ek:)', re.I)
_FIKRA_BAS_RE = re.compile(r'^\s*\((\d+)\)\s*')
_BENT_BAS_RE = re.compile(r'^\s*(?:\(([a-zçğıöşü]|\d+)\)|([a-zçğıöşü]|\d+)\))\s*')


def nfc_norm(s: str) -> str:
    """Unicode NFC + Türkçe I/İ duyarlı boşluk ve noktalama normalizasyonu."""
    s = unicodedata.normalize('NFC', s or '')
    return normal(s)


def ngrams_3(metin: str) -> set:
    kelimeler = re.findall(r'\w+', anahtar(metin))
    if len(kelimeler) < 3:
        return set(kelimeler)
    return {tuple(kelimeler[i:i + 3]) for i in range(len(kelimeler) - 2)}


def jaccard_3gram(a_set: set, b_set: set) -> float:
    if not a_set or not b_set:
        return 0.0
    return len(a_set & b_set) / len(a_set | b_set)


def kararl_id_uret(kanun: str, madde: str, metin: str) -> str:
    oz = hashlib.sha256(f'{kanun}\0{madde}\0{anahtar(metin)}'.encode('utf-8')).hexdigest()[:12].upper()
    return f'E5N_{oz}'


def korunan_ve_mevcut_indeksle():
    """Tüm test, doğrulama, altın, few-shot, v2 ve karantina kayıtlarını indeksler."""
    kelime_koru, madde_koru = korunan()

    ek_koruma_dosyalari = [
        'test_modern_kaynak.csv',
        'test_modern_insan_v2_taslak.csv',
        'degerlendirme_v3/anahtar.csv',
        'insan_v3_cikti_E1.csv',
        'insan_v3_cikti_E3.csv',
    ]
    for ad in ek_koruma_dosyalari:
        p = P / ad
        if p.exists():
            for x in oku(p):
                for alan in ('original', 'simplified', 'output', 'model_output'):
                    if x.get(alan):
                        kelime_koru[anahtar(x[alan])].add(ad)
                for k in maddeler(x):
                    madde_koru[k].add(ad)

    hakem_p = P / 'hakem_etiketli.csv'
    if hakem_p.exists():
        for x in oku(hakem_p):
            if x.get('bolum') == 'ayrilmis':
                for alan in ('original', 'simplified'):
                    if x.get(alan):
                        kelime_koru[anahtar(x[alan])].add('hakem_etiketli.csv:ayrilmis')
                for k in maddeler(x):
                    madde_koru[k].add('hakem_etiketli.csv:ayrilmis')

    for k, m in FEW_SHOT_MADDELERI:
        madde_koru[(str(k), str(m))].add('FEW_SHOT_MADDELERI')

    paralel_p = P / 'kanun_paralel_ciftler.csv'
    if paralel_p.exists():
        korunan_orig = set()
        for ad in ('test_gercek.csv', 'dogrulama_gercek.csv'):
            if (P / ad).exists():
                korunan_orig.update(anahtar(x['original']) for x in oku(P / ad) if x.get('original'))
        for x in oku(paralel_p):
            if anahtar(x.get('original', '')) in korunan_orig:
                cift = str(x.get('kanun_cifti', ''))
                if '-' in cift and x.get('yeni_madde'):
                    yeni_no = cift.split('-')[1]
                    madde_koru[(yeni_no, str(x['yeni_madde']))].add('kanun_paralel_test_madde')

    # Karantina ve daha önce reddedilen modern kayıtlar
    karantina = {}
    for ad in ['e5_aday/modern_380/ayrilan.csv', 'e5_aday/inceleme.csv']:
        p = P / ad
        if p.exists():
            for x in oku(p):
                kid = x.get('id', ad)
                for alan in ('kaynak', 'original', 'son_hedef', 'onceki_hedef'):
                    if x.get(alan):
                        karantina.setdefault(anahtar(x[alan]), f'{ad}:{kid}')

    v2 = oku(V2_PATH)
    v2_metin = {}
    v2_referanslar = []
    for x in v2:
        for alan in ('original', 'simplified'):
            v2_metin[anahtar(x[alan])] = f"v2:{x['id']}:{alan}"
        v2_referanslar.append((f"v2:{x['id']}", x['original'], ngrams_3(x['original']), anahtar(x['original'])))

    # Korunan metinler için 3-gram referansları (yakın kopya taraması)
    koru_referanslar = []
    for ad in (*AYRI, 'test_modern_kaynak.csv', 'test_modern_insan_v2_taslak.csv'):
        p = P / ad
        if not p.exists():
            continue
        for idx, x in enumerate(oku(p), 2):
            if ad == 'sentetik_modern_sade.csv' and x.get('kume') != 'dogrulama':
                continue
            for alan in ('original', 'simplified'):
                s = x.get(alan, '').strip()
                if s:
                    koru_referanslar.append((f'{ad}#{idx}:{alan}', s, ngrams_3(s), anahtar(s)))

    v2_madde_say = Counter((x['kanun'], x['madde']) for x in v2)
    return kelime_koru, madde_koru, karantina, v2_metin, v2_referanslar, koru_referanslar, v2_madde_say


def yakin_kopya_bul(metin: str, m_ng: set, m_ana: str, referanslar: list,
                    jaccard_esik: float = 0.80, seq_esik: float = 0.90):
    """En yakın kopya adayını döndürür (varsa: (etiket, yontem, puan))."""
    for etiket, ref_s, ref_ng, ref_ana in referanslar:
        if not ref_ng:
            continue
        # Hızlı ön eleme: ortak 3-gram yoksa veya uzunluk farkı çok büyükse SequenceMatcher'a gerek yok
        j = jaccard_3gram(m_ng, ref_ng)
        if j >= jaccard_esik:
            return etiket, 'jaccard_3gram', round(j, 4)
        if abs(len(m_ana) - len(ref_ana)) <= 0.15 * max(len(m_ana), len(ref_ana), 1):
            if len(m_ng & ref_ng) >= max(1, int(0.4 * min(len(m_ng), len(ref_ng)))):
                sm = SequenceMatcher(None, m_ana, ref_ana).ratio()
                if sm >= seq_esik:
                    return etiket, 'sequence_matcher', round(sm, 4)
    return None


def main():
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKEN))
    tok.no_padding()
    tok.no_truncation()

    (kelime_koru, madde_koru, karantina, v2_metin,
     v2_refs, koru_refs, v2_madde_say) = korunan_ve_mevcut_indeksle()

    tum_refs = koru_refs + v2_refs

    # JSONL oku
    kanun_kayitlari = {}
    with JSONL_PATH.open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            try:
                no = int(r.get('law_number'))
            except (TypeError, ValueError):
                continue
            if no in KANUNLAR:
                kanun_kayitlari[no] = r

    adaylar = []
    reddedilenler = []
    gorulen_id = set()
    gorulen_anahtar = {}

    for no in sorted(KANUNLAR):
        rec = kanun_kayitlari[no]
        url = rec.get('url', '')
        surum = rec.get('acceptance_date', '')
        maddeler_dict = maddelere_bol(rec['text'])

        for m_no, govde in maddeler_dict.items():
            km = (str(no), str(m_no))
            if km in madde_koru:
                reddedilenler.append({
                    'id': f'SKIP_{no}_{m_no}',
                    'kanun': str(no),
                    'madde': str(m_no),
                    'kaynak_sha256': '',
                    'neden': f"korunan_madde: {' | '.join(sorted(madde_koru[km]))}",
                })
                continue

            for ham_cumle in cumlelere_bol(govde):
                temiz_oncesi = cumle_temizle(ham_cumle)
                fikra_m = _FIKRA_BAS_RE.match(temiz_oncesi)
                fikra = fikra_m.group(1) if fikra_m else ''
                temiz_steps = []
                if fikra_m:
                    temiz_steps.append('fikra_basi_temizlendi')
                temiz = _FIKRA_BAS_RE.sub('', temiz_oncesi).strip()
                parcalar = kalintilardan_ayir(temiz)
                if len(parcalar) != 1 or parcalar[0] != temiz:
                    temiz_steps.append('dipnot_kalinti_ayrildi')

                for c in parcalar:
                    c = unicodedata.normalize('NFC', c.strip())
                    n = len(c.split())
                    if not (10 <= n <= 80):
                        continue
                    if not c.endswith('.') or kesik_kaynak(c) or _MULGA_BAS_RE.match(c):
                        continue
                    if _YURURLUK_RE.search(c):
                        continue
                    if c.count('(') != c.count(')') or re.search(r'\(\d+\)', c) or re.search(r'\. +\d+ +\(\d+\)', c):
                        continue

                    bent_m = _BENT_BAS_RE.match(c)
                    bent = (bent_m.group(1) or bent_m.group(2)) if bent_m else ''

                    tok_len = len(tok.encode(ONEK + c).ids)
                    if tok_len > 256:
                        continue

                    k_ana = anahtar(c)
                    c_sha = hashlib.sha256(c.encode('utf-8')).hexdigest()

                    if k_ana in kelime_koru:
                        reddedilenler.append({
                            'id': kararl_id_uret(str(no), str(m_no), c),
                            'kanun': str(no),
                            'madde': str(m_no),
                            'kaynak_sha256': c_sha,
                            'neden': f"korunan_metin: {' | '.join(sorted(kelime_koru[k_ana]))}",
                        })
                        continue
                    if k_ana in v2_metin:
                        reddedilenler.append({
                            'id': kararl_id_uret(str(no), str(m_no), c),
                            'kanun': str(no),
                            'madde': str(m_no),
                            'kaynak_sha256': c_sha,
                            'neden': f"v2_tekrar: {v2_metin[k_ana]}",
                        })
                        continue
                    if k_ana in karantina:
                        reddedilenler.append({
                            'id': kararl_id_uret(str(no), str(m_no), c),
                            'kanun': str(no),
                            'madde': str(m_no),
                            'kaynak_sha256': c_sha,
                            'neden': f"karantina_red: {karantina[k_ana]}",
                        })
                        continue
                    if k_ana in gorulen_anahtar:
                        continue

                    cid = kararl_id_uret(str(no), str(m_no), c)
                    if cid in gorulen_id:
                        raise ValueError(f'Kimlik çakışması: {cid}')

                    gorulen_id.add(cid)
                    gorulen_anahtar[k_ana] = cid

                    adaylar.append({
                        'id': cid,
                        'kanun': str(no),
                        'madde': str(m_no),
                        'fikra': fikra,
                        'bent': bent,
                        'kaynak_dosya': 'data/external/kanunlar/turkish_legislation_cleaned.jsonl',
                        'kaynak_url': url,
                        'surum': surum,
                        'erisim_tarihi': ERISIM_TARIHI,
                        'ham_metin': ham_cumle.strip(),
                        'original': c,
                        'temizleme': ','.join(temiz_steps) if temiz_steps else 'bosluk_normalize',
                        'kelime': n,
                        'kaynak_sha256': c_sha,
                        'v2_madde_sayisi': v2_madde_say[km],
                        'atesman': round(atesman(c), 2),
                        'tok_len': tok_len,
                        'durum': 'aday_havuz',
                    })

    print(f'Ham filtreden geçen benzersiz aday: {len(adaylar)} | Dışlanan korunan/tekrar: {len(reddedilenler)}')

    # Kotaya ve çeşitlilik kurallarına göre öncelikli seçim (toplam ~1050 aday seçip yakın kopya taramasından geçirelim)
    # 1. Kural: v2_madde_sayisi >= 5 olanları en sona bırak (mümkünse seçme)
    # 2. Kural: her kanunda 40-80 kelimelik (özellikle 50-80) ve zor (düşük ateşman) cümlelere öncelik ver
    # 3. Kural: 1. turda her yeni maddeden 1 kaynak, 2. turda en fazla 1 farklı kaynak daha

    kotalar = {
        '4857': 85,   # Kapasite ~44 madde -> 1. ve 2. tur ile ~75-85
        '6502': 80,   # Kapasite ~42 madde -> 1. ve 2. tur ile ~70-80
        '4721': 140,
        '6098': 140,
        '6102': 220,  # Uzun cümle kapasitesi en yüksek kanun
        '5271': 130,
        '5237': 130,
        '6100': 130,
    }

    rng = random.Random(42)
    secilenler = []

    for no_str, kota in kotalar.items():
        k_adaylar = [a for a in adaylar if a['kanun'] == no_str]
        # Sıralama: v2_madde_sayisi == 0 önce (<5 sonra, >=5 en sona), sonra 50-80, sonra 40-49, sonra 10-39 dengeli
        def oncelik_anahtari(a):
            v2_kat = 0 if a['v2_madde_sayisi'] == 0 else (1 if a['v2_madde_sayisi'] < 5 else 2)
            kel = a['kelime']
            uzun_kat = 0 if 50 <= kel <= 80 else (1 if 40 <= kel <= 49 else 2)
            return (v2_kat, uzun_kat, a['atesman'])

        # Madde gruplarına ayır
        madde_gruplari = defaultdict(list)
        for a in k_adaylar:
            madde_gruplari[a['madde']].append(a)
        for m_list in madde_gruplari.values():
            m_list.sort(key=oncelik_anahtari)

        # 1. Tur: her maddeden en iyi 1 aday
        tur1 = [m_list[0] for m_list in madde_gruplari.values()]
        # 2. Turda yalnız uzun (40-80) cümleleri veya kotası dolmayan kanunları (4857/6502) öne al
        tur2_uzun = [m_list[1] for m_list in madde_gruplari.values() if len(m_list) > 1 and m_list[1]['kelime'] >= 40]
        tur1_uzun = [a for a in tur1 if a['kelime'] >= 40]
        tur1_kisa = [a for a in tur1 if a['kelime'] < 40]
        rng.shuffle(tur1_kisa)
        sirali_adaylar = (
            sorted(tur1_uzun, key=oncelik_anahtari)
            + sorted(tur2_uzun, key=oncelik_anahtari)
            + sorted(tur1_kisa, key=lambda a: (0 if a['v2_madde_sayisi'] < 5 else 1))
        )

        alinan = []
        alinan_id = set()
        for a in sirali_adaylar:
            if len(alinan) >= kota:
                break
            # Yakın kopya kontrolü
            ng = ngrams_3(a['original'])
            ana = anahtar(a['original'])
            yk = yakin_kopya_bul(a['original'], ng, ana, tum_refs)
            if yk:
                reddedilenler.append({
                    'id': a['id'],
                    'kanun': a['kanun'],
                    'madde': a['madde'],
                    'kaynak_sha256': a['kaynak_sha256'],
                    'neden': f'yakin_kopya: {yk[0]} ({yk[1]}={yk[2]})',
                })
                continue
            alinan.append(a)
            alinan_id.add(a['id'])
            tum_refs.append((f"secilen:{a['id']}", a['original'], ng, ana))

        # 2. Tur (kota hala dolmadıysa, örn 4857 ve 6502): her maddeden en fazla 1 farklı kaynak daha
        if len(alinan) < kota:
            tur2 = [m_list[1] for m_list in madde_gruplari.values() if len(m_list) > 1]
            tur2_sirali = sorted(tur2, key=oncelik_anahtari)
            for a in tur2_sirali:
                if len(alinan) >= kota:
                    break
                if a['id'] in alinan_id:
                    continue
                ng = ngrams_3(a['original'])
                ana = anahtar(a['original'])
                yk = yakin_kopya_bul(a['original'], ng, ana, tum_refs)
                if yk:
                    reddedilenler.append({
                        'id': a['id'],
                        'kanun': a['kanun'],
                        'madde': a['madde'],
                        'kaynak_sha256': a['kaynak_sha256'],
                        'neden': f'yakin_kopya: {yk[0]} ({yk[1]}={yk[2]})',
                    })
                    continue
                alinan.append(a)
                alinan_id.add(a['id'])
                tum_refs.append((f"secilen:{a['id']}", a['original'], ng, ana))

        secilenler.extend(alinan)
        u40 = sum(1 for x in alinan if 40 <= x['kelime'] <= 80)
        u50 = sum(1 for x in alinan if 50 <= x['kelime'] <= 80)
        fm = len({x['madde'] for x in alinan})
        print(f'Seçilen {no_str}: {len(alinan):3d} (hedef {kota:3d}) | farklı madde: {fm:3d} | 40-80: {u40:3d} | 50-80: {u50:2d}')

    # Pilot (24 çift: her kanundan 3, farklı uzunluklardan) + gruplar halinde sırala
    pilot = []
    kalan_secilen = []
    by_k = defaultdict(list)
    for a in secilenler:
        by_k[a['kanun']].append(a)
    for no_str, lst in sorted(by_k.items()):
        uzun = [x for x in lst if x['kelime'] >= 50]
        orta = [x for x in lst if 40 <= x['kelime'] < 50]
        kisa = [x for x in lst if x['kelime'] < 40]
        p_k = []
        for havuz_sub in (uzun, orta, kisa):
            if havuz_sub and len(p_k) < 3:
                p_k.append(havuz_sub.pop(0))
        while len(p_k) < 3 and (uzun or orta or kisa):
            for havuz_sub in (orta, kisa, uzun):
                if havuz_sub and len(p_k) < 3:
                    p_k.append(havuz_sub.pop(0))
        pilot.extend(p_k)
        kalan_secilen.extend(uzun + orta + kisa)

    rng.shuffle(kalan_secilen)
    final_adaylar = pilot + kalan_secilen
    for idx, a in enumerate(final_adaylar):
        a['durum'] = 'pilot' if idx < 24 else f'grup_{(idx - 24) // 35 + 1:02d}'

    alanlar = [
        'id', 'kanun', 'madde', 'fikra', 'bent', 'kaynak_dosya', 'kaynak_url',
        'surum', 'erisim_tarihi', 'ham_metin', 'original', 'temizleme',
        'kelime', 'kaynak_sha256', 'durum',
    ]
    yaz(GEN_DIR / 'kaynak_adaylari.csv', [{k: a[k] for k in alanlar} for a in final_adaylar])
    yaz(GEN_DIR / 'reddedilen_kaynaklar.csv', reddedilenler)

    t40 = sum(1 for a in final_adaylar if 40 <= a['kelime'] <= 80)
    t50 = sum(1 for a in final_adaylar if 50 <= a['kelime'] <= 80)
    print(f'\nTOPLAM SEÇİLEN ADAY: {len(final_adaylar)} | 40-80 kelime: {t40} (%{100*t40/len(final_adaylar):.1f}) | 50-80 kelime: {t50} (%{100*t50/len(final_adaylar):.1f})')


if __name__ == '__main__':
    main()
