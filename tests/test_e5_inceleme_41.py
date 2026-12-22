"""E5 V10. Olumlu ve olumsuz örnekleri aynı kural sürümünde sınar."""
from collections import Counter

import pytest

from scripts import e5_inceleme_41 as i, e5_paketle as p
from scripts.e5_v9_kurallari import secim
from src.nli import satir


def kritik(a, b):
    return satir(a, b, (1, 1, 0, 0))["kritik"]


def kararlar():
    return i.oku(i.KARARLAR.read_bytes())


def test_karar_izi_ve_uyarilar():
    rows = kararlar()
    assert Counter(r["sinif"] for r in rows) == {"Anlam kaybı": 2, "Belirsizlik": 10, "Eşdeğer": 39}
    assert len({r["gerekce"] for r in rows}) == 51
    assert sum(bool(r["eski_hedef_yeni_kural"]) for r in rows) == 34
    assert sum(bool(r["son_uyari"]) for r in rows) == 23
    for r in rows:
        a, b, h = r["kaynak"], r["v9_hedef"], r["son_hedef"]
        ac = {}
        assert secim().satir(a, b, (1, 1, 0, 0), aciklama=ac)["kritik"]
        assert ac["kritik_neden"] == r["v9_uyari"]
        assert kritik(a, b) == bool(r["eski_hedef_yeni_kural"])
        assert kritik(a, h) == bool(r["son_uyari"])
        assert (b == h) == (r["sinif"] == "Eşdeğer")
        if b != h:
            assert not r["son_uyari"] and r["nli_risk"] == "0"
            assert float(r["atesman_fark"]) > 0 and float(r["kopya"]) < .85


def test_yalniz_on_iki_hedef_ve_kurallar_degisti():
    eski, yeni = (p.oku(i.E5 / v / "E5_deney.zip") for v in ("deney_v9", "deney_v10"))
    assert eski.keys() == yeni.keys()
    assert {k for k in yeni if eski[k] != yeni[k]} == {
        "E5_deney.ipynb", "BASLA.txt", "manifest.json", "e5_veri/egitim.csv", "e5_veri/anlam_koruma.py"}
    ham = eski["e5_veri/egitim.csv"]
    son = yeni["e5_veri/egitim.csv"]
    assert i.uygula(ham, kararlar()) == son
    hedef = {r["id"]: r["son_hedef"] for r in kararlar() if r["karar"] == "düzelt"}
    assert len(hedef) == 12 and len(i.oku(son)) == 3081
    for d, t in zip(i.oku(ham), i.oku(son), strict=True):
        if d["id"] in hedef:
            d.update(simplified=hedef.pop(d["id"]), duzeltildi="1")
        assert d == t
    assert not hedef
    assert not p.eskimis(i.E5 / "deney_v10")


def test_ikinci_okumada_sadece_son_metinler():
    form = i.oku((i.DIZIN / "ikinci_okuma.csv").read_bytes())
    for r, f in zip(kararlar(), form, strict=True):
        assert set(f) == {"id", "kanun", "madde", "kaynak", "aday", "karar", "duzeltme", "aciklama"}
        assert all(f[k] == r[k] for k in ("id", "kanun", "madde", "kaynak"))
        assert f["aday"] == r["son_hedef"]


@pytest.mark.parametrize("alan", ["id", "v9_hedef", "madde", "kaynak", "gerekce", "son_hedef", "karar", "sinif"])
def test_bozuk_karar_reddedilir(alan):
    rows = kararlar()
    rows[0][alan] = ""
    with pytest.raises(ValueError):
        i.uygula((i.E5 / "deney_v9/egitim.csv").read_bytes(), rows)


def test_taban_ve_tekrar_kontrolu():
    rows = kararlar()
    with pytest.raises(ValueError, match="V9"):
        i.uygula(b"", rows)
    with pytest.raises(ValueError, match="yinelenen"):
        i.uygula((i.E5 / "deney_v9/egitim.csv").read_bytes(), rows[:-1] + [rows[0]])


@pytest.mark.parametrize("no,once,sonra", [
    (1, "artırılır", "azaltılır"),
    (2, "ilgili kişi isteyince", "mahkeme isteyince"),
    (3, "teslim edilmediğinde", "teslim edildiğinde"),
    (4, "cezayı alır", "cezayı alabilir"),
    (5, "verilir", "verilebilir"),
    (7, "uygulanır", "uygulanmaz"),
    (8, "tek cezaya hükmedilir", "iki cezaya hükmedilir"),
    (9, "uygulanmaz", "uygulanır"),
    (12, "bildirimi dışında", "bildirimiyle"),
    (14, "oluştuğu", "satıldığı"),
    (14, "bir yıl", "bir ay"),
    (15, "kesin aciz", "geçici aciz"),
    (18, "yurt dışında", "yurt içinde"),
    (21, "yedek akçe dışında", "yedek akçe olarak"),
    (23, "rücu hakkını korur", "rücu hakkını kaybeder"),
    (24, "en erken", "en geç"),
    (29, "senet dışında", "senet yerine"),
    (30, "bir yıl önce", "bir yıl sonra"),
    (32, "hüküm yoksa", "hüküm varsa"),
    (33, "en çok", "en az"),
    (34, "suçlar dışında", "suçlar dahil"),
    (39, "ters düşmedikçe", "ters düştükçe"),
    (41, "altı ay", "altı yıl"),
    (42, "on yıl", "on ay"),
    (44, "iki yıllık", "üç yıllık"),
    (45, "ipotek dışında", "ipotek dahil"),
    (49, "cezayı alır", "cezayı almaz"),
    (50, "hakkı olmadan", "hakkı varken"),
    (51, "on beş yıldan", "on yıldan"),
])
def test_yeni_kural_dogruyu_gecirir_bozmayi_yakalar(no, once, sonra):
    r = kararlar()[no - 1]
    a, b = r["kaynak"], r["son_hedef"]
    assert once in b and not kritik(a, b)
    assert kritik(a, b.replace(once, sonra, 1))


def test_talep_sahibi_ve_yurt_disi():
    a = "Borçlunun istemi üzerine ücret indirilebilir."
    assert not kritik(a, "Borçlu isteyince ücret indirilebilir.")
    assert kritik(a, "Alacaklı isteyince ücret indirilebilir.")
    assert kritik(a, "Ücret indirilebilir.")
    assert not kritik("Yabancı bir memlekette bulunur.", "Yurt dışında bulunur.")
    assert kritik("Yurt dışında bulunur.", "Yurt içinde bulunur.")
    assert kritik("Yurt dışında bu kural uygulanır.", "Bu kural uygulanır.")


def test_baska_bir_hak_veya_istisna_ayni_anlama_gelmez():
    assert kritik("Satma hakkı olmamasına rağmen satar.", "Alma hakkı olmadan satar.")
    assert kritik("İpotekten başka rehin kurulamaz.", "Senet dışında rehin kurulamaz.")
    assert kritik("İpotekten başka rehin kurulamaz.", "İpotek dahil rehin kurulamaz.")
