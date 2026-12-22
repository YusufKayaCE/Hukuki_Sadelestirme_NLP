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
