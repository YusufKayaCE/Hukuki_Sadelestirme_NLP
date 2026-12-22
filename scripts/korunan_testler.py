"""Eğitime ve havuzlara girmemesi gereken testlerin tek listesi. Yeni bir test eklenince yalnız burası değişir.

Kullananlar: sentetik_birlestir.py, modern_cumle_havuzu.py, modeli_degerlendir.py
"""
import re
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parents[1] / "data" / "processed"
# Modeli ölçen, insan onaylı ya da kanundan gelen testler
TESTLER = ("test_gercek.csv", "test_modern_insan.csv", "test_modern_insan_v2.csv", "test_eski_yeni_v2.csv")
# Bu testler için ayrılmış kaynak cümleler (v3: insan değerlendirmesi)
KAYNAKLAR = ("test_modern_kaynak.csv", "test_modern_kaynak_v2.csv", "test_modern_kaynak_v3.csv")
_YENI_MADDE = re.compile(r"Kanun \d+-(\d+) \(md\. .+? -> (\d+)")


def maddeler(df) -> set:
    """{(kanun, madde)}. Eski-yeni çiftlerinde yeni kanunun maddesi alınır: hedef cümle oradan gelir."""
    m = set()
    if {"kanun", "madde"} <= set(df.columns):
        m |= {(int(k), int(x)) for k, x in zip(df["kanun"], df["madde"]) if str(k).isdigit() and str(x).isdigit()}
    if "source" in df:
        m |= {(int(e[1]), int(e[2])) for e in map(_YENI_MADDE.match, df["source"].astype(str)) if e}
    return m


def korunan(klasor=P) -> list:
    """Korunan dosyaların tabloları. Biri eksikse durur: eksik test, fark edilmeyen sızıntı demektir."""
    eksik = [f for f in TESTLER + KAYNAKLAR if not (Path(klasor) / f).is_file()]
    if eksik:
        raise SystemExit(f"Korunan test dosyası bulunamadı: {', '.join(eksik)}")
    return [pd.read_csv(Path(klasor) / f, keep_default_na=False) for f in TESTLER + KAYNAKLAR]
