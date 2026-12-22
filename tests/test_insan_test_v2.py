import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import insan_test_v2 as v  # noqa: E402


def test_paylar_eksik_kanunun_payini_digerlerine_dagitir():
    pay = v.paylar({1: 100, 2: 3, 3: 100}, 48)
    assert pay[2] == 3 and sum(pay.values()) == 48 and abs(pay[1] - pay[3]) <= 1


def test_paylar_madde_yetmezse_toplam_eksik_kalir():
    assert v.paylar({1: 2, 2: 1}, 10) == {1: 2, 2: 1}


def _taslak(tmp_path, kararlar, duzeltmeler=None):
    n = len(kararlar)
    d = pd.DataFrame({"no": range(n), "kanun": 6098, "madde": range(n), "zorluk": "zor",
                      "original": [f"kaynak {i}." for i in range(n)], "taslak": [f"taslak {i}." for i in range(n)],
                      "karar": kararlar, "duzeltme": duzeltmeler or [""] * n, "not": ""})
    yol = tmp_path / "taslak.csv"
    d.to_csv(yol, index=False, encoding="utf-8-sig")
    return yol


def test_dondur_kararlari_uygular_ve_ozet_yazar(tmp_path):
    yol = _taslak(tmp_path, ["E", "d", "H"], ["", "düzeltilmiş 1.", ""])
    out = v.dondur(str(yol), str(tmp_path / "test.csv"), en_az=2)
    assert out["simplified"].tolist() == ["taslak 0.", "düzeltilmiş 1."]
    assert (tmp_path / "test.csv.sha256").read_text(encoding="utf-8").split()[1] == "test.csv"


@pytest.mark.parametrize("kararlar,duzeltmeler", [(["E", ""], None), (["E", "D"], ["", " "])])
def test_dondur_eksik_inceleme_kabul_etmez(tmp_path, kararlar, duzeltmeler):
    with pytest.raises(SystemExit):
        v.dondur(str(_taslak(tmp_path, kararlar, duzeltmeler)), str(tmp_path / "test.csv"), en_az=1)


def test_dondur_en_az_kabul_ister_ve_uzerine_yazmaz(tmp_path):
    with pytest.raises(SystemExit):
        v.dondur(str(_taslak(tmp_path, ["E", "H"])), str(tmp_path / "test.csv"), en_az=2)
    (tmp_path / "var.csv").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        v.dondur(str(_taslak(tmp_path, ["E"])), str(tmp_path / "var.csv"), en_az=1)
