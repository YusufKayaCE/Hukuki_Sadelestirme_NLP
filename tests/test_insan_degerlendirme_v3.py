import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import insan_degerlendirme_v3 as v  # noqa: E402


@pytest.fixture
def kur(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "P", str(tmp_path))
    monkeypatch.setattr(v, "D", str(tmp_path / "d"))
    k = ["k1.", "k2.", "k3."]
    pd.DataFrame({"original": k, "output": ["a1.", "a2.", "k3."]}).to_csv(tmp_path / "insan_v3_cikti_E1.csv", index=False)
    pd.DataFrame({"original": k, "output": ["a1.", "b2.", "k3."]}).to_csv(tmp_path / "insan_v3_cikti_E3.csv", index=False)
    return tmp_path


def _doldur(yol, anlam, sadelik, dil):
    f = pd.read_csv(yol, encoding="utf-8-sig", keep_default_na=False)
    f["anlam"], f["sadelik"], f["dil"] = anlam, sadelik, dil
    f.to_csv(yol, index=False, encoding="utf-8-sig")


def test_kappa_tam_uyum_ve_sinirlar():
    assert v.kappa([0, 1, 2, 2], [0, 1, 2, 2], 0, 2) == pytest.approx(1.0)
    assert v.kappa([0, 2, 0, 2], [2, 0, 2, 0], 0, 2) < 0
    lo, hi = v.wilson(5, 100)
    assert 0 < lo < 0.05 < hi < 0.15


def test_form_ayni_adayi_bir_kez_sorar_ve_anahtari_korur(kur):
    a = v.form(["A", "B"])
    assert len(a) == 4 and set(a.loc[a["output"] == "a1.", "sistem"]) == {"E1|E3"}
    f = pd.read_csv(kur / "d" / "form_A.csv", encoding="utf-8-sig")
    assert list(f.columns) == ["no", "kaynak", "aday", "anlam", "sadelik", "dil", "notlar"]
    with pytest.raises(SystemExit):
        v.form(["A"])


def test_eksik_ya_da_gecersiz_puan_kabul_edilmez(kur):
    v.form(["A"])
    _doldur(kur / "d" / "form_A.csv", [2, 2, 3, 1], 3, 3)
    with pytest.raises(SystemExit):
        v.oku_formlar()


def test_puanla_sistemleri_ayirir_ve_uyumu_raporlar(kur):
    a = v.form(["A", "B"])
    anlam = [0 if s == "E1" else 2 for s in a["sistem"]]
    for d in "AB":
        _doldur(kur / "d" / f"form_{d}.csv", anlam, 4, 3)
    r = v.puanla()
    satir = {s.split("|")[1].strip(): s for s in r.splitlines() if s.startswith("| E")}
    assert "| 33.3 (" in satir["E1"] and "| 0.0 (" in satir["E3"]
    assert "- anlam: 1.00" in r


@pytest.mark.parametrize("hata", ["eksik", "tekrar", "aday", "kaynak", "no"])
def test_form_anahtarla_birebir_eslesmeli(kur, hata):
    v.form(["A"])
    yol = kur / "d" / "form_A.csv"
    _doldur(yol, 2, 4, 3)
    d = pd.read_csv(yol, keep_default_na=False).iloc[::-1].reset_index(drop=True)
    d.to_csv(yol, index=False)
    assert len(v.oku_formlar()) == 4
    if hata == "eksik":
        d = d.iloc[1:]
    elif hata == "tekrar":
        d.loc[0] = d.loc[1]
    else:
        d.loc[0, hata] = 888 if hata == "no" else "başka metin"
    d.to_csv(yol, index=False)
    with pytest.raises(SystemExit):
        v.oku_formlar()


def test_yedek_ayri_model_veya_hakem_sayilmaz(kur):
    (kur / "insan_v3_cikti_E3_yedek_20261222_125924.csv").write_text("eski", encoding="utf-8")
    a = v.form(["A"])
    assert set(a.sistem) == {"E1", "E3", "E1|E3"}
    _doldur(kur / "d" / "form_A.csv", 2, 4, 3)
    (kur / "d" / "form_A_yedek_20261222_125924_1.csv").write_text("eski", encoding="utf-8")
    assert len(v.oku_formlar()) == len(a)


def test_modelin_eksik_kaynagi_forma_girmez(kur):
    yol = kur / "insan_v3_cikti_E1.csv"
    pd.read_csv(yol).iloc[1:].to_csv(yol, index=False)
    with pytest.raises(SystemExit, match="model çıktısı"):
        v.form(["A"])
    assert not (kur / "d" / "anahtar.csv").exists()


def test_gecmis_uyarilari_ortak_adayi_bir_kez_sayar(kur):
    from scripts.koruma_olc import olc
    v.form(["A", "B"])
    for d in "AB":
        _doldur(kur / "d" / f"form_{d}.csv", 2 if d == "A" else 0, 4, 3)
    r = olc(v.oku_formlar(), lambda a, b: (0,0,1,1))
    assert r.index.tolist() == [0] and r.loc[0, "adet"] == r.loc[0, "nli"] == 3
