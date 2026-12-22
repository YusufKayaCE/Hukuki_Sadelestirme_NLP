"""E5 veri genişletme — otomatik kalite kapıları, yerel NLI ölçümü ve birleştirme.

Kullanım:
    python -X utf8 -B -m scripts.e5_genisletme_dogrula [--nli-yok] [--sadece-grup pilot]
"""
import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import unicodedata

from tokenizers import Tokenizer

from scripts.e5_ciftler import MODEL, REV, oku, sha
from scripts.e5_genisletme_kaynak import (
    GEN_DIR,
    V2_PATH,
    jaccard_3gram,
    korunan_ve_mevcut_indeksle,
    ngrams_3,
)
from scripts.e5_incele import ONEK, ROOT, TOKEN, anahtar, cakisma, yaz
from scripts.sade_filtreler import (
    _META,
    atesman,
    kapsam_kaybi,
    kip_kaybi,
    kopya_orani,
    olumsuz,
    sayilar,
    terim_kaybi,
)
from scripts.v3_risk_deneyi import normal, uyarilar
from src.anlam_koruma import sayilar_degisti, yapisal_risk

KAYNAK_CSV = GEN_DIR / 'kaynak_adaylari.csv'
RED_KAYNAK_CSV = GEN_DIR / 'reddedilen_kaynaklar.csv'
DENEMELER_JSONL = GEN_DIR / 'denemeler.jsonl'
NLI_CACHE_CSV = GEN_DIR / 'nli_cache.csv'
ALAN = {
    '4721': 'Medeni hukuk',
    '4857': 'İş hukuku',
    '5237': 'Ceza hukuku',
    '5271': 'Ceza muhakemesi',
    '6098': 'Borçlar hukuku',
    '6100': 'Hukuk muhakemesi',
    '6102': 'Ticaret hukuku',
    '6502': 'Tüketici hukuku',
}
TERIM_INCELEME = (
    'tebliğ', 'tebligat', 'tescil', 'temerrü', 'müdafi',
    'feragat', 'rücu', 'muaccel', 'zamanaşım', 'müteselsil',
    'şerh', 'kıyas', 'kötüniyet', 'iyiniyet', 'taşınır',
    'tefhim', 'hamil', 'mülkiyet',
)
_EK_BASLANGIC = re.compile(r'^(?:yani[,:\s]|bu maddeye göre|bu hükme göre|özetle[,:\s]|kısacası[,:\s])', re.I)
_TR_HARF = re.compile(r'[çğıöşüÇĞİÖŞÜ]')
_SONLAR = re.compile(r'[.!?]+(?=\s|$)')


def sonlar(s: str) -> int:
    return len(_SONLAR.findall(s))


def boy_grubu(n: int) -> str:
    return next(
        ad for limit, ad in [(20, '01-19'), (30, '20-29'), (40, '30-39'), (50, '40-49'), (float('inf'), '50-80')]
        if n < limit
    )


def pair_sha(a: str, b: str) -> str:
    return hashlib.sha256((a + '\0' + b).encode('utf-8')).hexdigest()


def nli_hesapla_eksikler(eksik_ciftler: list, cache: dict) -> dict:
    """eksik_ciftler: [(psha, a, b), ...] -> güncellenmiş cache döndürür."""
    if not eksik_ciftler:
        return cache
    import numpy as np
    import onnxruntime as ort

    for name, digest in [
        ('model_quantized.onnx', '27c39e884c14b03cf46cfc5485971b6db70ff330220d93dfe729c63fde43af0e'),
        ('tokenizer.json', '3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810'),
    ]:
        if sha(MODEL / name) != digest:
            raise ValueError(f'Beklenmeyen NLI dosyası: {name}')

    nli_tok = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    nli_tok.no_padding()
    nli_tok.no_truncation()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 6
    opt.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL / 'model_quantized.onnx'), opt, providers=['CPUExecutionProvider'])
    inputs = [s.name for s in sess.get_inputs()]

    for i, (psha, a, b) in enumerate(eksik_ciftler, 1):
        enc = nli_tok.encode_batch([(a, b), (b, a)])
        n = max(len(enc[0].ids), len(enc[1].ids))
        if n > 512:
            cache[psha] = {
                'pair_sha256': psha,
                'token': str(n),
                'kaynak_hedef': '',
                'hedef_kaynak': '',
                'celiski_kh': '',
                'celiski_hk': '',
            }
            continue
        # İki yönün token uzunlukları aynı olmayabilir; padding ile hizala
        ids = np.zeros((2, n), dtype=np.int64)
        mask = np.zeros((2, n), dtype=np.int64)
        tids = np.zeros((2, n), dtype=np.int64)
        for row_idx, e in enumerate(enc):
            L = len(e.ids)
            ids[row_idx, :L] = e.ids
            mask[row_idx, :L] = 1
            tids[row_idx, :L] = e.type_ids
        data = {'input_ids': ids, 'attention_mask': mask, 'token_type_ids': tids}
        y = sess.run(None, {k: data[k] for k in inputs})[0].astype(float)
        p = np.exp(y - y.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        cache[psha] = {
            'pair_sha256': psha,
            'token': str(n),
            'kaynak_hedef': f'{p[0, 0]:.6f}',
            'hedef_kaynak': f'{p[1, 0]:.6f}',
            'celiski_kh': f'{p[0, 2]:.6f}',
            'celiski_hk': f'{p[1, 2]:.6f}',
        }
        if i % 50 == 0:
            print(f'NLI hesaplandı: {i}/{len(eksik_ciftler)}', flush=True)

    yaz(NLI_CACHE_CSV, [cache[k] for k in sorted(cache)])
    return cache


def bicim_ve_kural_denetle(a: str, b: str, skor: dict, tok_a: int, tok_b: int):
    """Zorunlu engelleri ve uyarıları ayrı döndürür."""
    engeller = []
    uyari_list = []

    b_norm = unicodedata.normalize('NFC', (b or '').strip())
    if not b_norm:
        engeller.append('boş hedef')
        return engeller, uyari_list
    if not b_norm.endswith(('.', '!', '?')):
        engeller.append('eksik son veya kesik')
    if _META.search(b_norm) or _EK_BASLANGIC.match(b_norm):
        engeller.append('bozuk biçim veya ek başlangıç')
    if (b_norm.startswith('"') and b_norm.endswith('"')) or (b_norm.startswith('“') and b_norm.endswith('”')):
        engeller.append('tüm cümle tırnak içinde')
    if anahtar(a) == anahtar(b_norm):
        engeller.append('aynı metin')
    if not _TR_HARF.search(b_norm) and _TR_HARF.search(a):
        uyari_list.append('türkçe karakter eksik')

    if max(tok_a, tok_b) > 256:
        engeller.append('256 belirteç sınırı')

    if sayilar(a) != sayilar(b_norm) or sayilar_degisti(a, b_norm):
        engeller.append('sayı')
    if olumsuz(a) != olumsuz(b_norm):
        engeller.append('olumsuzluk')

    for ad, fn in (('terim', terim_kaybi), ('kip', kip_kaybi), ('kapsam', kapsam_kaybi)):
        res = fn(a, b_norm)
        if res:
            engeller.append(f'{ad}: {",".join(res)}')

    risk = yapisal_risk(a, b_norm)
    if risk:
        engeller.append(risk)

    u_v3 = uyarilar(a, b_norm)
    if u_v3:
        uyari_list.extend(u_v3)

    kayip_t = [w for w in TERIM_INCELEME if w in normal(a) and w not in normal(b_norm)]
    if kayip_t:
        uyari_list.append('terim incelemesi: ' + ','.join(kayip_t))

    atesman_fark = round(atesman(b_norm) - atesman(a), 4)
    if atesman_fark <= 0:
        engeller.append('Ateşman artışı yok')

    oran = len(b_norm.split()) / max(1, len(a.split()))
    if not (0.65 <= oran <= 1.45):
        uyari_list.append('uzunluk oranı')

    k_oran = kopya_orani(a, b_norm)
    if k_oran >= 0.85:
        uyari_list.append('yüksek örtüşme')

    if not skor or not skor.get('kaynak_hedef'):
        uyari_list.append('NLI ölçülemedi')
    else:
        p, q, c, d = [float(skor[k]) for k in ('kaynak_hedef', 'hedef_kaynak', 'celiski_kh', 'celiski_hk')]
        if not all(math.isfinite(z) and 0 <= z <= 1 for z in (p, q, c, d)):
            raise ValueError('NLI değeri geçersiz')
        if max(c, d) >= 0.35:
            engeller.append('yüksek çelişki')
        else:
            if p < 0.25:
                uyari_list.append('NLI ekleme riski')
            if q < 0.25:
                uyari_list.append('NLI kayıp riski')
            if max(c, d) >= 0.15:
                uyari_list.append('NLI çelişki riski')

    return engeller, uyari_list


def yakin_eslesme_kontrol(metin: str, ref_list: list, esik_j: float = 0.80, esik_s: float = 0.90):
    m_ng = ngrams_3(metin)
    m_ana = anahtar(metin)
    for etiket, ref_ng, ref_ana in ref_list:
        if not ref_ng:
            continue
        j = jaccard_3gram(m_ng, ref_ng)
        if j >= esik_j:
            return f'{etiket} (jaccard={j:.3f})'
        if abs(len(m_ana) - len(ref_ana)) <= 0.15 * max(len(m_ana), len(ref_ana), 1):
            if len(m_ng & ref_ng) >= max(1, int(0.4 * min(len(m_ng), len(ref_ng)))):
                sm = SequenceMatcher(None, m_ana, ref_ana).ratio()
                if sm >= esik_s:
                    return f'{etiket} (seq={sm:.3f})'
    return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nli-yok', action='store_true', help='NLI hesaplamasını atla (yalnız önbellekteki puanlar)')
    ap.add_argument('--sadece-grup', default='', help='Yalnız belirli durum/grup etiketli adayları işle')
    args = ap.parse_args()

    kaynaklar = oku(KAYNAK_CSV)
    if args.sadece_grup:
        kaynaklar = [k for k in kaynaklar if k['durum'] == args.sadece_grup]

    deneme_gruplari = {}
    if DENEMELER_JSONL.exists():
        with DENEMELER_JSONL.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                deneme_gruplari.setdefault(d['id'], []).append(d)
        for lst in deneme_gruplari.values():
            lst.sort(key=lambda x: int(x['tur']))

    nli_cache = {r['pair_sha256']: r for r in oku(NLI_CACHE_CSV)} if NLI_CACHE_CSV.exists() else {}

    # Eksik NLI çiftlerini topla
    eksik_nli = []
    seen_psha = set()
    for k in kaynaklar:
        cid = k['id']
        if cid not in deneme_gruplari:
            continue
        son_hedef = deneme_gruplari[cid][-1]['sonra'].strip()
        if not son_hedef:
            continue
        psha = pair_sha(k['original'], son_hedef)
        if psha not in nli_cache and psha not in seen_psha:
            eksik_nli.append((psha, k['original'], son_hedef))
            seen_psha.add(psha)

    if eksik_nli and not args.nli_yok:
        nli_cache = nli_hesapla_eksikler(eksik_nli, nli_cache)

    tok = Tokenizer.from_file(str(TOKEN))
    tok.no_padding()
    tok.no_truncation()

    (kelime_koru, madde_koru, karantina, v2_metin,
     v2_refs, koru_refs, _) = korunan_ve_mevcut_indeksle()
    mevcut_refs_fast = [(et, ng, ana) for et, _, ng, ana in (koru_refs + v2_refs)]
    kabul_refs_fast = []
    gorulen_kabul_ana = {}

    v2_rows = oku(V2_PATH)
    denetim_list = []
    kabul_list = []
    inceleme_list = []
    red_list = list(oku(RED_KAYNAK_CSV)) if RED_KAYNAK_CSV.exists() else []
    notlar = [
        'E5 GENİŞLETME v1 | DEĞİŞİKLİK VE DENETİM DÖKÜMÜ | 18 Aralık 2026',
        '',
    ]

    for k in kaynaklar:
        cid = k['id']
        a = k['original']
        turler = deneme_gruplari.get(cid, [])
        if not turler:
            continue
        ilk_hedef = turler[0]['sonra'].strip()
        son_d = turler[-1]
        son_hedef = son_d['sonra'].strip()
        duzeltildi = int(son_hedef != ilk_hedef)
        ikinci_okuma = son_d.get('ikinci_okuma', 'bekliyor')

        psha = pair_sha(a, son_hedef)
        skor = nli_cache.get(psha, {})
        tok_a, tok_b = [len(e.ids) for e in tok.encode_batch([ONEK + a, son_hedef])]
        engeller, uyari_list = bicim_ve_kural_denetle(a, son_hedef, skor, tok_a, tok_b)

        # Çapraz sızıntı ve tekrar kontrolü (hedef için de!)
        b_ana = anahtar(son_hedef)
        if b_ana in kelime_koru:
            engeller.append('hedef korunan metinle eşleşti')
        elif b_ana in v2_metin:
            engeller.append(f'hedef v2 ile eşleşti ({v2_metin[b_ana]})')
        elif b_ana in gorulen_kabul_ana:
            engeller.append(f'hedef önceki kabulle eşleşti ({gorulen_kabul_ana[b_ana]})')
        elif anahtar(a) in gorulen_kabul_ana:
            engeller.append(f'kaynak önceki kabulle eşleşti ({gorulen_kabul_ana[anahtar(a)]})')

        en_yakin = yakin_eslesme_kontrol(son_hedef, mevcut_refs_fast + kabul_refs_fast)
        if en_yakin:
            uyari_list.append(f'yakın kopya: {en_yakin}')

        if ikinci_okuma == 'ret':
            engeller.append('ikinci_okuma_ret')
        elif ikinci_okuma == 'inceleme':
            uyari_list.append('ikinci_okuma_inceleme')

        if engeller:
            karar = 'ret'
        elif uyari_list:
            karar = 'inceleme'
        else:
            karar = 'kabul'

        a_fark = round(atesman(son_hedef) - atesman(a), 4)
        k_oran = round(kopya_orani(a, son_hedef), 4)
        bolme = int(sonlar(son_hedef) > sonlar(a))

        kayit = {
            'id': cid,
            'kanun': k['kanun'],
            'madde': k['madde'],
            'grup': k['durum'],
            'karar': karar,
            'duzeltildi': duzeltildi,
            'ikinci_okuma': ikinci_okuma,
            'engeller': ' | '.join(engeller),
            'uyarilar': ' | '.join(uyari_list),
            'en_yakin': en_yakin,
            'sayilar_kaynak': ','.join(sayilar(a)),
            'sayilar_hedef': ','.join(sayilar(son_hedef)),
            'tok_kaynak': tok_a,
            'tok_hedef': tok_b,
            'atesman_fark': a_fark,
            'kopya_orani': k_oran,
            'bolme': bolme,
            'kaynak_hedef': skor.get('kaynak_hedef', ''),
            'hedef_kaynak': skor.get('hedef_kaynak', ''),
            'celiski_kh': skor.get('celiski_kh', ''),
            'celiski_hk': skor.get('celiski_hk', ''),
            'gerekce': son_d.get('gerekce', ''),
            'original': a,
            'ilk_hedef': ilk_hedef,
            'simplified': son_hedef,
        }
        denetim_list.append(kayit)

        if karar == 'kabul':
            gorulen_kabul_ana[anahtar(a)] = cid
            gorulen_kabul_ana[b_ana] = cid
            kabul_refs_fast.append((f'yeni:{cid}', ngrams_3(son_hedef), b_ana))
            kabul_list.append({
                'id': cid,
                'original': a,
                'simplified': son_hedef,
                'prefix': ONEK,
                'kanun': k['kanun'],
                'madde': k['madde'],
                'kume': 'egitim',
                'source': 'genisletme_v1_llm',
                'kaynak_turu': 'sentetik_modern',
                'duzeltildi': str(duzeltildi),
            })
        elif karar == 'inceleme':
            inceleme_list.append(kayit)
        else:
            red_list.append({
                'id': cid,
                'kanun': k['kanun'],
                'madde': k['madde'],
                'kaynak_sha256': k['kaynak_sha256'],
                'neden': ' | '.join(engeller),
            })

        notlar.extend([
            f"{cid} | {k['kanun']} md. {k['madde']} | {karar} | tur={len(turler)} | duzeltildi={duzeltildi}",
            f"Kaynak : {a}",
            f"İlk    : {ilk_hedef}",
            f"Son    : {son_hedef}",
            f"Hata/Gerekçe : {son_d.get('hata_turu', 'yok')} — {son_d.get('gerekce', '')}",
            f"Uyarı/Engel  : {('ENGEL: ' + ' | '.join(engeller)) if engeller else 'Engel yok'} ; {('UYARI: ' + ' | '.join(uyari_list)) if uyari_list else 'Uyarı yok'}",
            '',
        ])

    if args.sadece_grup:
        say = Counter(x['karar'] for x in denetim_list)
        print(f"Grup {args.sadece_grup} özeti: {dict(say)}")
        for x in denetim_list:
            if x['karar'] != 'kabul':
                print(f"  {x['id']} ({x['karar']}): engel=[{x['engeller']}] uyari=[{x['uyarilar']}]")
        return

    # Tam çıktı dosyalarını yaz
    if denetim_list:
        yaz(GEN_DIR / 'denetim.csv', denetim_list)
    if kabul_list:
        yaz(GEN_DIR / 'kabul_yeni.csv', kabul_list)
    if inceleme_list:
        yaz(GEN_DIR / 'inceleme.csv', inceleme_list)
    if red_list:
        yaz(GEN_DIR / 'reddedilen.csv', red_list)

    v3_rows = v2_rows + kabul_list
    yaz(GEN_DIR / 'egitim_e5_aday_v3.csv', v3_rows)

    (GEN_DIR / 'DEGISIKLIKLER.txt').write_text('\n'.join(notlar), encoding='utf-8-sig')

    # Dağılım tablosu (v2, yeni, v3)
    dagilim_rows = []
    for etiket, grup_rows in [('v2', v2_rows), ('yeni_kabul', kabul_list), ('v3_birlesik', v3_rows)]:
        if not grup_rows:
            continue
        kelimeler = [len(r['original'].split()) for r in grup_rows]
        u40_80 = sum(40 <= n <= 80 for n in kelimeler)
        u50_80 = sum(50 <= n <= 80 for n in kelimeler)
        bol_say = sum(sonlar(r['simplified']) > sonlar(r['original']) for r in grup_rows)
        ort_say = sum(kopya_orani(r['original'], r['simplified']) >= 0.85 for r in grup_rows)
        ates_fark = [atesman(r['simplified']) - atesman(r['original']) for r in grup_rows]
        dagilim_rows.append({
            'kume': etiket,
            'kanun': 'Tümü',
            'alan': 'Tümü',
            'adet': len(grup_rows),
            'pay_yuzde': 100.0,
            'farkli_madde': len({(r['kanun'], r['madde']) for r in grup_rows}),
            'kelime_40_80': u40_80,
            'kelime_40_80_yuzde': round(100 * u40_80 / len(grup_rows), 2),
            'kelime_50_80': u50_80,
            'kelime_50_80_yuzde': round(100 * u50_80 / len(grup_rows), 2),
            'bolme_adet': bol_say,
            'bolme_yuzde': round(100 * bol_say / len(grup_rows), 2),
            'yuksek_ortusme': ort_say,
            'atesman_medyan_fark': round(median(ates_fark), 2),
        })
        for k_no in sorted(ALAN):
            sub = [r for r in grup_rows if r['kanun'] == k_no]
            if not sub:
                continue
            skel = [len(r['original'].split()) for r in sub]
            su40 = sum(40 <= n <= 80 for n in skel)
            su50 = sum(50 <= n <= 80 for n in skel)
            sbol = sum(sonlar(r['simplified']) > sonlar(r['original']) for r in sub)
            sort = sum(kopya_orani(r['original'], r['simplified']) >= 0.85 for r in sub)
            sates = [atesman(r['simplified']) - atesman(r['original']) for r in sub]
            dagilim_rows.append({
                'kume': etiket,
                'kanun': k_no,
                'alan': ALAN[k_no],
                'adet': len(sub),
                'pay_yuzde': round(100 * len(sub) / len(grup_rows), 2),
                'farkli_madde': len({(r['kanun'], r['madde']) for r in sub}),
                'kelime_40_80': su40,
                'kelime_40_80_yuzde': round(100 * su40 / len(sub), 2),
                'kelime_50_80': su50,
                'kelime_50_80_yuzde': round(100 * su50 / len(sub), 2),
                'bolme_adet': sbol,
                'bolme_yuzde': round(100 * sbol / len(sub), 2),
                'yuksek_ortusme': sort,
                'atesman_medyan_fark': round(median(sates), 2),
            })
    yaz(GEN_DIR / 'dagilim_once_sonra.csv', dagilim_rows)

    # durum.json
    tamamlanan_gruplar = sorted({x['grup'] for x in denetim_list})
    durum = {
        'tamamlanan_gruplar': tamamlanan_gruplar,
        'taranan_aday': len(denetim_list),
        'kabul': len(kabul_list),
        'inceleme': len(inceleme_list),
        'ret': sum(1 for x in denetim_list if x['karar'] == 'ret'),
        'v3_toplam': len(v3_rows),
        'son_guncelleme': '2026-12-18',
    }
    (GEN_DIR / 'durum.json').write_text(json.dumps(durum, ensure_ascii=False, indent=2), encoding='utf-8')

    # manifest.json (kendi özetini içine alma!)
    izlenen = [
        V2_PATH, TOKEN, KAYNAK_CSV, DENEMELER_JSONL, NLI_CACHE_CSV,
        GEN_DIR / 'denetim.csv', GEN_DIR / 'kabul_yeni.csv',
        GEN_DIR / 'egitim_e5_aday_v3.csv', GEN_DIR / 'dagilim_once_sonra.csv',
        GEN_DIR / 'DEGISIKLIKLER.txt', GEN_DIR / 'durum.json',
        ROOT / 'scripts/e5_genisletme_kaynak.py', ROOT / 'scripts/e5_genisletme_dogrula.py',
    ]
    for opt_p in (GEN_DIR / 'inceleme.csv', GEN_DIR / 'reddedilen.csv', GEN_DIR / 'RAPOR.txt'):
        if opt_p.exists():
            izlenen.append(opt_p)
    manifest = {
        'surum': 'genisletme_v1',
        'tarih': '2026-12-18',
        'tohum': 42,
        'nli_rev': REV,
        'esikler': {
            'celiski_ret': 0.35,
            'celiski_uyari': 0.15,
            'cikarim_uyari': 0.25,
            'max_token': 256,
            'uzunluk_orani': [0.65, 1.45],
            'max_kopya_uyari': 0.85,
            'jaccard_3gram': 0.80,
            'sequence_matcher': 0.90,
        },
        'sayilar': durum,
        'sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in izlenen if p.exists()},
    }
    (GEN_DIR / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Doğrulama tamamlandı:', durum)


if __name__ == '__main__':
    main()
