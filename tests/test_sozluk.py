"""Sözlük: başka anlamdaki sözcükler terim sayılmaz, gerçek terimler ekleriyle bulunmaya devam eder."""
import pytest

from src.dictionary_helper import LegalDictionaryHelper

SOZLUK = LegalDictionaryHelper()


def terimler(cumle):
    return [m["term"] for m in SOZLUK.find_legal_terms(cumle)]


@pytest.mark.parametrize("cumle", [
    "Tanık olmayan kişi ifade verdi.", "Define bulan kişi bildirir.", "Defin ruhsatı alınır.", "Rehine alan kişi",
    "Cariye ve kabile sözcükleri", "İcrai davranış", "Tazminatı öder.", "Kararlı bir tutum", "Hükümlü kişi başvurur.",
    "Sözleşme hükümsüzdür.", "Sulh hukuk mahkemesi", "SULH CEZA HÂKİMİ", "Menkul kıymetler", "Cari hesap",
])
def test_baska_anlam_terim_sayilmaz(cumle):
    assert not {"ifa", "defi", "rehin", "cari", "kabil", "icra", "tazmin", "karar", "hüküm", "sulh",
                "menkul"} & set(terimler(cumle))


@pytest.mark.parametrize("cumle,beklenen", [
    ("Borcun ifasını ister.", "ifa"), ("Aynen ifadan kaçınır.", "ifa"), ("Defiler ileri sürülür.", "defi"),
    ("Rehinli alacak", "rehin"), ("Zararı tazmin eder.", "tazmin"), ("Hükmün gerekçesi", "hüküm"),
    ("Taraflar sulh oldu.", "sulh"), ("Hapis cezası verilir.", "hapis"), ("Kabil olan işlem", "kabil"),
    ("Menkul malların satışı", "menkul"), ("Mahkemenin kararıyla", "karar"),
])
def test_gercek_terim_bulunur(cumle, beklenen):
    assert beklenen in terimler(cumle)


def test_hapis_hakki_ceza_degildir():
    m, = SOZLUK.find_legal_terms("Alacaklı hapis hakkını kullanır.".replace("Alacaklı", "Kişi"))
    assert m["term"] == "hapis hakkı" and "cezaevi" not in m["plain"]
    assert "cezaevi" not in SOZLUK.replace_terms("Tanık ifade verdi, hapis hakkı doğdu.")
    assert "borcu ödeme" not in SOZLUK.replace_terms("Tanık ifade verdi.")
