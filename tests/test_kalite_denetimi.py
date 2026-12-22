"""Kalite denetimi örneklemi: python -m pytest tests -q"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from kalite_denetimi import dengeli_ornekle, oran_tablosu, wilson_araligi, yollar  # noqa: E402


def _df(sayim):
    return pd.DataFrame([{"kanun": k, "i": i} for k, n in sayim.items() for i in range(n)])


def test_bol_veride_kanunlara_esit_dagilir():
    s = dengeli_ornekle(_df({"A": 100, "B": 100, "C": 100}), 30, seed=1)
    assert s["kanun"].value_counts().to_dict() == {"A": 10, "B": 10, "C": 10}


def test_az_satirli_kanun_tamamen_alinir_kalan_digerlerine_gecer():
    s = dengeli_ornekle(_df({"A": 100, "B": 100, "C": 2}), 30, seed=1)
    assert s["kanun"].value_counts().to_dict() == {"A": 14, "B": 14, "C": 2}


def test_istenen_sayi_tam_tutar_ve_tekrar_yoktur():
    df = _df({"A": 40, "B": 33, "C": 7, "D": 0})
    s = dengeli_ornekle(df, 50, seed=3)
    assert len(s) == 50 and not s.index.duplicated().any()


def test_ayni_seed_ayni_ornek():
    df = _df({"A": 50, "B": 50})
    assert dengeli_ornekle(df, 20, seed=7).index.tolist() == dengeli_ornekle(df, 20, seed=7).index.tolist()


def test_veri_azsa_tumu_doner():
    assert len(dengeli_ornekle(_df({"A": 3, "B": 2}), 50, seed=1)) == 5


def test_sifir_istenirse_bos_doner():
    assert len(dengeli_ornekle(_df({"A": 5}), 0, seed=1)) == 0


def test_etiketsiz_yollar_ilk_denetim_dosyalaridir_etiketli_yollar_ayridir():
    eski, yeni = yollar(""), yollar("v3")
    assert os.path.basename(eski["denetim"]) == "kalite_denetimi.csv"
    assert os.path.basename(eski["anahtar"]) == "kalite_denetimi_anahtar.csv"
    assert os.path.basename(yeni["denetim"]) == "kalite_denetimi_v3.csv"
    assert os.path.basename(yeni["anahtar"]) == "kalite_denetimi_anahtar_v3.csv"


def test_wilson_araligi_bilinen_degerler():
    # 16/150 (ilk denetim), elle hesap: merkez 0,1165 ± 0,0498 -> %6,7–%16,6
    alt, ust = wilson_araligi(16, 150)
    assert round(alt, 3) == 0.067 and round(ust, 3) == 0.166
    assert wilson_araligi(0, 200)[0] == 0.0


def test_oran_tablosu_grup_basina_hata_ve_guven_araligi():
    df = pd.DataFrame({"uretici": ["a"] * 100 + ["b"] * 50,
                       "hata": [True] * 5 + [False] * 95 + [True] * 10 + [False] * 40})
    t = oran_tablosu(df, "uretici")
    assert t.loc["a", "hata"] == 5 and t.loc["a", "n"] == 100 and t.loc["a", "oran"] == 0.05
    assert t.loc["b", "oran"] == 0.2
    assert t.loc["a", "ust"] == wilson_araligi(5, 100)[1]
    assert list(t.index) == ["a", "b"]          # hata oranına göre artan
