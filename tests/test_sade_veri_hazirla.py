"""eski_yeni testinin tam/temiz ayrımı (spec S7): python -m pytest tests -q"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from sade_veri_hazirla import sayi_bayraklari  # noqa: E402


def test_sayisi_degisen_eski_yeni_cifti_temiz_degildir():
    t = pd.DataFrame({
        "original": ["Ceza iki yıl hapistir.", "Süre on gündür.", "Altın kaynak beş gün."],
        "simplified": ["Ceza üç yıl hapistir.", "Süre on gündür.", "Altın hedef 5 gün."],
        "test_turu": ["eski_yeni_kanun", "eski_yeni_kanun", "altin_modern"],
    })
    b = sayi_bayraklari(t)
    assert b["sayi_degismis"].tolist() == [True, False, False]
    assert b["eski_yeni_temiz"].tolist() == [False, True, False]


def test_satirlar_ve_mevcut_sutunlar_degismez():
    t = pd.DataFrame({"original": ["A beş."], "simplified": ["A altı."], "source": ["x"],
                      "test_turu": ["eski_yeni_kanun"]})
    b = sayi_bayraklari(t)
    assert b[t.columns].equals(t)


def test_yeniden_bolme_ayrilmis_maddeleri_ve_test_bayraklarini_korur(monkeypatch):
    import sade_veri_hazirla as v
    import korunan_testler as kt
    cikti = {}
    monkeypatch.setattr(sys, "argv", ["sade_veri_hazirla.py", "--yenile"])
    monkeypatch.setattr(v, "csv_yaz", lambda d, yol, *args: cikti.update({os.path.basename(yol): d}))
    monkeypatch.setattr(v, "yaz", lambda *args: None)
    v.main()
    assert set(cikti) == {"egitim_gercek.csv", "dogrulama_gercek.csv"}
    e, d = cikti["egitim_gercek.csv"], cikti["dogrulama_gercek.csv"]
    assert len(e) and len(d)
    assert not kt.cakisma(e, [d, *kt.korunan()]).any()
    assert not kt.cakisma(d, kt.korunan()).any()
