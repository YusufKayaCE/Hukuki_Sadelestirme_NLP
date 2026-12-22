"""İnsan kararı bekleyen listeler: doğru satırlar seçilir, doldurulmuş örnekten hata oranı okunur."""
import pandas as pd
import pytest

from scripts import inceleme_listeleri as il


def test_hukukcu_listesi():
    d = il.hukukcu_listesi()
    o = d[d.oncelik == 1]
    assert o.grup.value_counts().to_dict() == {"Altın test çifti": 17, "Eğitim çifti": 15, "Sözlük": 7,
                                               "Doğrulama çifti": 1, "İnsan testi v2": 1}
    k = o.set_index("kimlik")
    assert k.loc["dogrulama 297", "ozgun"].startswith("Geçici işçi çalıştıran işveren")
    assert "iki durumda" in k.loc["satır 35", "sade"]
    assert "müebbet" in k.loc["altin_10", "ozgun"] and "yazılı" in k.loc["altin_8", "sade"]
    assert (d.karar == "").all()


def test_tek_hakem_raporu(tmp_path, capsys):
    yol = tmp_path / "x.csv"
    pd.DataFrame({"hata": ["EVET"] * 6 + ["hayır "] * 94, "not": "x"}).to_csv(yol, index=False, encoding="utf-8-sig")
    pd.DataFrame({"hata": ["", "EVET"], "not": "x"}).to_csv(tmp_path / "y.csv", index=False)
    with pytest.raises(SystemExit, match="1 satırda"):
        il.rapor(tmp_path / "y.csv")
    assert il.rapor(yol) == (6, 100) and "ayrılmalı" in capsys.readouterr().out


def test_rapor_ornek_butunlugu(tmp_path):
    ornek = il.tek_hakem_ornegi()
    yol = tmp_path / "dolu.csv"
    ornek.iloc[::-1].assign(hata="hayır").to_csv(yol, index=False)
    assert il.rapor(yol, ornek=ornek) == (0, len(ornek))
    ornek.iloc[1:].assign(hata="hayır").to_csv(yol, index=False)
    with pytest.raises(SystemExit, match="Örnek eksik"):
        il.rapor(yol, ornek=ornek)
