"""Eğitime ve havuzlara girmemesi gereken testlerin tek listesi. Yeni bir test eklenince yalnız burası değişir.

Kullananlar: sentetik_birlestir.py, modern_cumle_havuzu.py, sade_veri_hazirla.py, e5_paketle.py
"""
import re
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parents[1] / "data" / "processed"
# Modeli ölçen, insan onaylı ya da kanundan gelen testler
TESTLER = ("test_gercek.csv", "test_modern_insan.csv", "test_modern_insan_v2.csv", "test_eski_yeni_v2.csv")
# Bu testler için ayrılmış kaynak cümleler (v3: insan değerlendirmesi)
KAYNAKLAR = ("test_modern_kaynak.csv", "test_modern_kaynak_v2.csv", "test_modern_kaynak_v3.csv",
             "test_modern_kaynak_v4.csv")
REFERANS = "e5_aday/inceleme_40/referans_adaylari.csv"
_YENI_MADDE = re.compile(r"Kanun \d+-(\d+) \(md\. .+? -> (\d+)")


def _numara(n):
    # Boş hücre karışınca pandas 6098'i 6098.0 olarak okuyabilir.
    m = re.fullmatch(r"(\d+)(?:\.0+)?", str(n).strip())
    return int(m[1]) if m else None


def _madde_satirlari(df):
    for k, m, kaynak in zip(*(df[ad] if ad in df else [""] * len(df) for ad in ("kanun", "madde", "source"))):
        k, m = _numara(k), _numara(m)
        bulunan = {(k, m)} if k is not None and m is not None else set()
        eslesme = _YENI_MADDE.match(str(kaynak))
        if eslesme:
            bulunan.add((int(eslesme[1]), int(eslesme[2])))
        yield bulunan


def maddeler(df) -> set:
    """Açık madde kimlikleri ile eski-yeni çiftinin hedef maddelerini birlikte al."""
    return {m for satir in _madde_satirlari(df) for m in satir}


def _metinler(df):
    for ad in ("original", "simplified"):
        if ad in df:
            yield df[ad].fillna("").astype(str).str.split().str.join(" ")


def cakisma(df, ayrilanlar):
    """Kaynak veya hedef, ayrılan metinlerin ya da maddelerin herhangi biriyle örtüşüyor mu?"""
    metin, madde = set(), set()
    for t in ayrilanlar:
        madde.update(maddeler(t))
        for alan in _metinler(t):
            metin.update(alan)
    metin.discard("")
    maske = pd.Series([bool(s & madde) for s in _madde_satirlari(df)], index=df.index, dtype=bool)
    for alan in _metinler(df):
        maske |= alan.isin(metin)
    return maske


def korunan(klasor=P, *, gercek=None) -> list:
    """Korunan dosyaların tabloları. Biri eksikse durur: eksik test, fark edilmeyen sızıntı demektir."""
    dosyalar = [f for f in TESTLER + KAYNAKLAR if gercek is None or f != "test_gercek.csv"]
    dosyalar.append(REFERANS)
    eksik = [f for f in dosyalar if not (Path(klasor) / f).is_file()]
    if eksik:
        raise SystemExit(f"Korunan test dosyası bulunamadı: {', '.join(eksik)}")
    testler = [pd.read_csv(Path(klasor) / f, keep_default_na=False) for f in dosyalar]
    return testler if gercek is None else [gercek, *testler]
