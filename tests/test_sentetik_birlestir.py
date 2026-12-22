import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import sentetik_birlestir as sb  # noqa: E402


def _zincir(n=40):
    return pd.DataFrame(dict(original=[f"Kaynak cümle {i} hükmü uygulanır." for i in range(n)],
                             simplified=[f"Cümle {i} kuralı geçerlidir." for i in range(n)],
                             kanun=6098, madde=[i // 2 for i in range(n)], kabul=[i % 5 != 0 for i in range(n)]))


def test_yalniz_kabul_madde_duzeyinde_dogrulama_ve_test_disi():
    z = _zincir()
    test = pd.DataFrame(dict(original=[z["original"][1]], kanun=6098, madde=[19]))
    son, r = sb.birlestir(z, [test], en_az=0)
    assert r["yeni_kabul"] == 32 and r["test_atilan"] == 3      # cümle 1 + madde 19 (38, 39)
    assert len(son) == 29 and set(son["kume"]) == {"egitim", "dogrulama"}
    assert 2 <= son["kume"].eq("dogrulama").sum() <= 5
    m = sb.madde_anahtari(son)
    assert not set(m[son["kume"] == "egitim"]) & set(m[son["kume"] == "dogrulama"])
    assert list(son.columns) == sb.SUTUNLAR and son["kopya_orani"].between(0, 1).all()


def test_taban_kumesi_korunur_yinelenen_cumlede_yeni_tutulur_madde_kumesi_miras():
    z = _zincir()
    taban = pd.DataFrame(dict(original=[z["original"][2], "Taban cümlesi."], simplified=["eski", "taban sade"],
                              source="eski", kaynak_turu="sentetik_modern", kume=["egitim", "dogrulama"],
                              kanun=6098, madde=[1, 7], atesman_kazanc=0.0, kopya_orani=0.5))
    son, r = sb.birlestir(z, [], taban, en_az=0)
    assert r["taban_yinelenen_atilan"] == 1
    assert son.loc[son["original"] == z["original"][2], "simplified"].item() == z["simplified"][2]
    assert son.loc[son["original"] == "Taban cümlesi.", "kume"].item() == "dogrulama"
    assert set(son.loc[son["madde"] == 7, "kume"]) == {"dogrulama"}   # tabandaki madde 7 doğrulamada


def test_en_az_dogrulama_sayisi():
    son, _ = sb.birlestir(_zincir(), [], en_az=10)
    assert 10 <= son["kume"].eq("dogrulama").sum() <= 11          # madde 2 çiftli: hedefi en fazla 1 aşar
