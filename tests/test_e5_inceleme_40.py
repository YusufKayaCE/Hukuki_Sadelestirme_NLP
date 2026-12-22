"""40. aşama. Formlar ve testler dondurulmuş, E5 V9 ayrı bir adaydır."""
import json
from collections import Counter

import pytest

from scripts import e5_inceleme_40 as i, e5_paketle as p


def kararlar():
    return i.oku(i.KARARLAR.read_bytes())


def test_karar_ve_denetim_kaydi():
    i.denetle()
    h, g = kararlar()[:41], kararlar()[41:]
    assert Counter(t["islem"] for t in h) == {"düzelt": 31, "koru": 10}
    assert Counter(t["islem"] for t in g) == {"düzelt": 34, "koru": 64, "V8 düzeltmesini koru": 2}
    assert sum(t["sinif"] == "Dil" for t in g) == 10
    assert all(t["nli_risk"] == "0" for t in h + g if t["tur"] != "Sözlük")


def test_v8_v9_yalniz_kayitli_farklar():
    a, b = (p.oku(p.E5 / v / "E5_deney.zip") for v in ("deney_v8", "deney_v9"))
    assert set(a) == set(b)
    assert {k for k in b if a[k] != b[k]} == {
        "manifest.json", "BASLA.txt", "E5_deney.ipynb", "e5_veri/egitim.csv", "e5_veri/dogrulama.csv"}
    ayrilan = {r["id"] for r in i.oku(i.AYRILAN.read_bytes())}
    assert len(ayrilan) == 9
    degisen = {r["kimlik"]: r["hedef"] for r in kararlar()
               if r["tur"] in {"Eğitim çifti", "Doğrulama çifti"} and r["islem"] == "düzelt"}
    for ad, n in [("egitim", 3081), ("dogrulama", 436)]:
        eski, yeni = (i.oku(x[f"e5_veri/{ad}.csv"]) for x in (a, b))
        assert len(yeni) == n
        beklenen = []
        for sira, d in enumerate(eski, 1):
            k = d.get("id", f"dogrulama {sira}")
            if k in ayrilan:
                continue
            if k in degisen:
                d["simplified"] = degisen.pop(k)
                if ad == "egitim":
                    d["duzeltildi"] = "1"
            beklenen.append(d)
        assert yeni == beklenen
    assert not degisen
    hucreler = json.loads(b["E5_deney.ipynb"])["cells"]
    assert "3081 eğitim" in "".join(hucreler[0]["source"])
    assert "(3081,300,136)" in "".join(hucreler[4]["source"])


@pytest.mark.parametrize("alan", ["kimlik", "ozgun", "v8_hedef", "hedef", "gerekce", "madde"])
def test_bozuk_karar_durur(alan):
    k = kararlar()
    k[17][alan] = ""
    with pytest.raises(ValueError):
        i.uygula(p.oku(p.E5 / "deney_v8/E5_deney.zip"), k)


def test_tekrar_ve_taban_degisimini_reddet():
    k = kararlar()
    with pytest.raises(ValueError, match="yinelenen"):
        i.eslestir(k[:-1] + [k[0]])
    with pytest.raises(ValueError, match="tabanı"):
        i.uygula({"e5_veri/egitim.csv": b""}, k)


def test_hukuki_ayrimlar_ve_ayri_referanslar():
    k = {r["kimlik"]: r for r in kararlar()}
    assert "oniki yıldan veya sekiz" in k["altin_10"]["ozgun"]
    assert "oniki yıldan onsekiz" in k["altin_10"]["kaynak"]
    assert "on iki yıldan on sekiz" in k["altin_10"]["hedef"]
    assert "ölümüyle birlikte" in k["altin_11"]["hedef"]
    assert "asılsız" not in k["altin_12"]["hedef"]
    assert "Geçici işçi çalıştıran işveren" in k["dogrulama 297"]["hedef"]
    assert "ödeme gününden itibaren yirmi gün içinde" in k["M1310"]["hedef"]
    assert "kişisel ilişki kurulmasını isteme hakkı" in k["M1875"]["hedef"]
    assert "Bu durumda" in k["M2056"]["hedef"] and "Bu durumda" in k["M1899"]["hedef"]
    assert "geçici madde 6/3" in k["M1783"]["gerekce"]
    assert "taşınmaz" in k["rehin"]["hedef"] and "borçlar" in k["tereke"]["hedef"]
    assert "devletleştirme" not in k["kamulaştırma"]["hedef"]
    assert len(i.oku(i.REFERANS.read_bytes())) == 18


def test_ikinci_okuma_kaynaklari_ve_bos_kararlar():
    for yol, ham in i.ikinci_okuma(kararlar()):
        beklenen, form = i.oku(ham), i.oku(yol.read_bytes())
        assert len(form) == len(beklenen)
        for r, ilk in zip(form, beklenen):
            assert r.keys() == ilk.keys()
            assert all(r[k] == ilk[k] for k in ("no", "tur", "kimlik", "ozgun", "sade"))


def test_dis_dogrulama_dosyasi_izlenir(tmp_path):
    hedef = tmp_path / "yeni"
    p.uret(hedef)
    (hedef / "dogrulama.csv").write_bytes(b"")
    assert p.eskimis(hedef) == ["dogrulama.csv"]
