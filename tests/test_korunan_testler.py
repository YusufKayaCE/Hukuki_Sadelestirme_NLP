"""Korunan testler tek listeden gelir; bugünkü eğitim verisinde hiçbiri yoktur."""
import sys
from pathlib import Path

import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "scripts"))
import korunan_testler as kt  # noqa: E402
import sentetik_birlestir as sb  # noqa: E402


def test_maddeler_iki_bicimden_okunur():
    assert kt.maddeler(pd.DataFrame({"kanun": ["4721", ""], "madde": ["384", ""]})) == {(4721, 384)}
    assert kt.maddeler(pd.DataFrame({"source": ["Kanun 818-6098 (md. 2 -> 27)", "Altin Standart"]})) == {(6098, 27)}


def test_klasordeki_her_test_listede():
    var = {p.name for p in kt.P.glob("test_*.csv")} - {"test_modern_insan_v2_taslak.csv"}
    assert var == set(kt.TESTLER + kt.KAYNAKLAR)


def test_eksik_test_dosyasi_durdurur(tmp_path):
    with pytest.raises(SystemExit, match="test_gercek.csv"):
        kt.korunan(tmp_path)


@pytest.mark.parametrize("ad", ["sentetik_modern_sade.csv", "e5_aday/deney_v5/egitim.csv",
                                "e5_aday/deney_v5/dogrulama.csv"])
def test_egitim_verisinde_sizinti_yok(ad):
    df = pd.read_csv(kt.P / ad, keep_default_na=False, dtype=str)
    df["original"] = df["original"].str.strip()
    for s in ("kanun", "madde"):
        df[s] = df.get(s, "")
    # İlk yedi küme ile geçmiş ölçüm, sonrasında madde numarası eklenen altın adaylar.
    testler = kt.korunan()
    assert sb.test_disi(df, testler[:-1])[1] == 0
    assert sb.test_disi(df, testler)[1] == (9 if ad.endswith("/egitim.csv") else 0)


def test_iki_yonde_hedef_ve_madde_taranir():
    df = pd.DataFrame({"original": ["X", "Y", "Z", "Bir  örnek", "D"],
                       "simplified": ["Bir örnek", "A", "B", "C", "E"],
                       "source": ["", "Kanun 818-6098 (md. 2 -> 27)", "", "", ""],
                       "kanun": [None, None, 6098, None, None], "madde": [None, None, 27, None, None]})
    test = pd.DataFrame({"original": ["Bir örnek"], "kanun": [6098], "madde": [27]})
    assert kt.cakisma(df, [test]).tolist() == [True, True, True, True, False]
    assert kt.maddeler(df.iloc[[2]]) == {(6098, 27)}


@pytest.mark.parametrize("ad,adet", [("egitim_gercek.csv", 35), ("egitim_gercek_v2.csv", 50)])
def test_tarihsel_eski_yeni_verisinde_bilinen_cakismalar_ayrilir(ad, adet):
    # Bu iki eski dosya testlerden önce oluşturuldu. Çakışmalar örtük olarak sıfır sayılamaz.
    df = pd.read_csv(kt.P / ad, keep_default_na=False, dtype=str)
    assert sb.test_disi(df, kt.korunan()[:-1])[1] == adet
    temiz, atilan = sb.test_disi(df, kt.korunan())
    assert atilan == adet + 1
    assert not kt.cakisma(temiz, kt.korunan()).any()
