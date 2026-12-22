"""Havuz cümlelerinin dipnot/fıkra kalıntısı temizliği: python -m pytest tests -q"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from modern_cumle_havuzu import ek_havuz_sec, kalintilardan_ayir, kesik_kaynak  # noqa: E402


def test_temiz_cumle_aynen_kalir():
    c = "Kiracı, kira bedelini her ayın ilk haftasında öder."
    assert kalintilardan_ayir(c) == [c]


@pytest.mark.parametrize("cumle, beklenen", [
    ("Faiz alan kişi cezalandırılır. [96] (2) Suçun örgütle işlenmesi hâlinde ceza artırılır.",
     ["Faiz alan kişi cezalandırılır.", "Suçun örgütle işlenmesi hâlinde ceza artırılır."]),
    ("Usul ve esaslar Bakanlıkça belirlenir. [13] Bu maddeye aykırılık hâlinde ceza verilir.",
     ["Usul ve esaslar Bakanlıkça belirlenir.", "Bu maddeye aykırılık hâlinde ceza verilir."]),
    ("Satıcıya idari para cezası verilir. (2) Ancak tekrarında ceza iki kat uygulanır.",
     ["Satıcıya idari para cezası verilir.", "Ancak tekrarında ceza iki kat uygulanır."]),
])
def test_dipnot_ve_birlesik_fikra_ayri_cumlelere_bolunur(cumle, beklenen):
    assert kalintilardan_ayir(cumle) == beklenen


def test_mulga_ve_yarim_parcalar_atilir():
    # "(…)" mülga metin; "[28]" sonrası "3 üncü..." cümle ortasından başlayan bir parça
    c = "İşverene her işçi için yüz Türk Lirası, (…) [28] 3 üncü maddesinin ikinci fıkrasına aykırı davranana ceza verilir."
    assert kalintilardan_ayir(c) == []


def test_cumle_ici_parantezli_sayi_bolunmez():
    c = "Bu süre (3) aydır ve uzatılamaz."
    assert kalintilardan_ayir(c) == [c]


def _aday(kanun, n, bas=0):
    return pd.DataFrame({"original": [f"K{kanun} cümle {i}." for i in range(bas, bas + n)],
                         "kanun": kanun, "madde": range(bas, bas + n), "atesman": [float(i) for i in range(bas, bas + n)]})


def test_ek_havuz_mevcut_cumleleri_almaz_ve_kanun_basi_toplam_siniri_uygular():
    aday = pd.concat([_aday(1, 20), _aday(2, 6)], ignore_index=True)
    mevcut = aday[aday["atesman"] < 5]                 # her kanundan 5 cümle zaten havuzda
    ek = ek_havuz_sec(aday, mevcut, kanun_basina_toplam=12, seed=42)
    assert not set(ek["original"]) & set(mevcut["original"])
    assert ek.groupby("kanun").size().to_dict() == {1: 7, 2: 1}   # 12 - 5 = 7; kanun 2'de yalnız 1 cümle kaldı


def test_ek_havuz_once_zor_cumleleri_secer_ve_tekrarlanabilir():
    aday = _aday(1, 100)
    mevcut = aday.head(0)
    ek = ek_havuz_sec(aday, mevcut, kanun_basina_toplam=10, seed=42)
    assert set(range(7)) <= set(ek["madde"])                      # en düşük Ateşman'lı %70 (7 cümle)
    assert ek.equals(ek_havuz_sec(aday, mevcut, kanun_basina_toplam=10, seed=42))


@pytest.mark.parametrize("cumle", [
    "Taşınmazların alımı, satımı, rehnedilmesi ve bunlar üzerinde başka bir aynî hak kurulması, 3.",
    "Uyuşturucu veya uyarıcı madde imal ve ticareti (madde 188), 9.",
    "IV- İşçinin gözaltına alınması veya tutuklanması halinde devamsızlığın 17 nci maddedeki bildirim süresini aşması.",
    "II. Bu hâlde sözleşme feshedilir.",
])
def test_bent_ve_sayim_parcasi_kesik_kaynaktir(cumle):
    assert kesik_kaynak(cumle)


@pytest.mark.parametrize("cumle", [
    "Bu süre konut veya tatil amaçlı taşınmaz mallarda beş yıldır.",
    "Bu madde 2019 yılında 7. kez değiştirilen hükümlere göre uygulanır.",
    "İşveren, 29 uncu maddeye göre bildirimde bulunur.",
    "İlgili tutar 1.500 Türk Lirasıdır.",
])
def test_tam_cumle_kesik_sayilmaz(cumle):
    assert not kesik_kaynak(cumle)
