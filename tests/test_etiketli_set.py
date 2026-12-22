"""Etiketli hakem setinin geliştirme/ayrılmış bölünmesi (spec S33): python -m pytest tests -q"""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from etiketli_set import GELISTIRME, AYRILMIS, asama1_ekle, duzeltmeleri_uygula, madde_grubuyla_bol  # noqa: E402


def _df():
    satir = []
    for madde in range(60):
        hatali = madde % 5 == 0                       # 12 madde hatalı
        for j in range(1 + madde % 3):                # bazı maddelerde birden çok çift
            satir.append({"kanun": 6098, "madde": madde, "hata": "evet" if hatali and j == 0 else "hayır"})
    return pd.DataFrame(satir)


def test_ayni_madde_iki_bolume_dusmez():
    b = madde_grubuyla_bol(_df(), oran=0.5, seed=42)
    bolumler = b.groupby(["kanun", "madde"])["bolum"].nunique()
    assert (bolumler == 1).all()
    assert set(b["bolum"]) == {GELISTIRME, AYRILMIS}


def test_hatali_cift_iki_bolume_dengeli_dagilir():
    b = madde_grubuyla_bol(_df(), oran=0.5, seed=42)
    hata = b[b["hata"] == "evet"]["bolum"].value_counts()
    assert abs(hata[GELISTIRME] - hata[AYRILMIS]) <= 2       # toplam 12 hatalı madde


def test_satir_kaybolmaz_ve_tekrarlanabilir():
    df = _df()
    b = madde_grubuyla_bol(df, oran=0.5, seed=42)
    assert len(b) == len(df)
    assert b["bolum"].tolist() == madde_grubuyla_bol(df, oran=0.5, seed=42)["bolum"].tolist()


def _etiketli():
    return pd.DataFrame({"kaynak_set": ["v2", "v2", "v3"], "kaynak_id": [1, 2, 1], "hata": ["hayır", "evet", "hayır"],
                         "not": ["", "eski not", ""], "bolum": [GELISTIRME, GELISTIRME, AYRILMIS]})


def test_duzeltme_yalniz_dolu_satirlari_uygular_ve_ilk_etiketi_saklar():
    duz = pd.DataFrame({"kaynak_set": ["v2", "v2"], "kaynak_id": [1, 2], "yeni_hata": ["EVET", ""],
                        "yeni_not": ["fesih -> iptal", ""]})
    b = duzeltmeleri_uygula(_etiketli(), duz)
    assert b["hata"].tolist() == ["evet", "evet", "hayır"]
    assert b["ilk_hata"].tolist() == ["hayır", "evet", "hayır"]
    assert "fesih -> iptal" in b.loc[0, "not"] and b.loc[1, "not"] == "eski not"


def test_ayrilmis_sete_duzeltme_reddedilir():
    duz = pd.DataFrame({"kaynak_set": ["v3"], "kaynak_id": [1], "yeni_hata": ["evet"], "yeni_not": [""]})
    with pytest.raises(SystemExit):
        duzeltmeleri_uygula(_etiketli(), duz)


def test_eslesmeyen_ya_da_gecersiz_duzeltme_reddedilir():
    with pytest.raises(SystemExit):
        duzeltmeleri_uygula(_etiketli(), pd.DataFrame({"kaynak_set": ["v2"], "kaynak_id": [9], "yeni_hata": ["evet"],
                                                       "yeni_not": [""]}))
    with pytest.raises(SystemExit):
        duzeltmeleri_uygula(_etiketli(), pd.DataFrame({"kaynak_set": ["v2"], "kaynak_id": [1], "yeni_hata": ["belki"],
                                                       "yeni_not": [""]}))


def _bolunmus():
    return pd.DataFrame({"kaynak_set": ["v2", "v3"], "kaynak_id": [1, 1], "kanun": [6098, 6098], "madde": [10, 20],
                         "original": ["a", "b"], "simplified": ["a2", "b2"], "hata": ["hayır", "evet"],
                         "not": ["", ""], "bolum": [GELISTIRME, AYRILMIS], "ilk_hata": ["hayır", "evet"]})


def test_asama1_isaretlileri_gelistirmeye_eklenir():
    isaretli = pd.DataFrame({"id": [1, 2], "kanun": [5237, 5237], "madde": [250, 133], "original": ["x", "y"],
                             "simplified": ["x2", "y2"], "hata": ["EVET", "hayir"], "not": ["rol tersine", ""]})
    anahtar = pd.DataFrame({"id": [1, 2], "uretici": ["gemma4", "qwen3_32b"]})
    b = asama1_ekle(_bolunmus(), isaretli, anahtar)
    a1 = b[b["kaynak_set"] == "a1"]
    assert len(b) == 4 and (a1["bolum"] == GELISTIRME).all()
    assert a1["hata"].tolist() == ["evet", "hayır"] and a1["uretici"].tolist() == ["gemma4", "qwen3_32b"]
    assert (a1["ilk_hata"] == a1["hata"]).all()


def test_asama1_maddesi_ayrilmis_sette_varsa_durur():
    isaretli = pd.DataFrame({"id": [1], "kanun": [6098], "madde": [20], "original": ["x"], "simplified": ["x2"],
                             "hata": ["hayır"], "not": [""]})
    with pytest.raises(SystemExit):
        asama1_ekle(_bolunmus(), isaretli, pd.DataFrame({"id": [1], "uretici": ["gemma4"]}))
