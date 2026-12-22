"""39. aşama. Karar izi, karşıt örnekler ve sürümler arası değişiklik sınırı."""
import pytest

from scripts import e5_inceleme_39 as inceleme
from scripts import e5_paketle as paket
from src.nli import satir


def test_guncel_pakette_incelenmemis_yeni_risk_yok():
    inceleme.denetle()


def test_yalniz_kararli_hedefler_degisti():
    once = paket.oku(paket.E5 / "deney_v7/E5_deney.zip")
    sonra = paket.oku(paket.E5 / "deney_v8" / "E5_deney.zip")
    assert once["e5_veri/dogrulama.csv"] == sonra["e5_veri/dogrulama.csv"]
    karar = inceleme.oku(inceleme.KARARLAR.read_bytes())
    hedefler = {r["id"]: r["son_hedef"] for r in karar if r["karar"] == "düzelt"}
    assert len(hedefler) == 69
    eski, yeni = (inceleme.oku(d["e5_veri/egitim.csv"]) for d in (once, sonra))
    assert len(eski) == len(yeni) == 3090
    for a, b in zip(eski, yeni):
        if a["id"] in hedefler:
            assert a["simplified"] != b["simplified"]
            assert b == dict(a, simplified=hedefler[a["id"]], duzeltildi="1")
        else:
            assert a == b
    assert sum(bool(r["son_kritik"]) for r in karar) == 51


def test_ikinci_kontrol_ozgun_formu_degistirmez():
    form = inceleme.oku((paket.E5.parent / "inceleme_listeleri/tek_hakem_ornek.csv").read_bytes())
    takip = inceleme.oku((inceleme.KARARLAR.parent / "ikinci_kontrol.csv").read_bytes())
    veri = {r["id"]:r for r in inceleme.oku((paket.E5 / "deney_v8" / "egitim.csv").read_bytes())}
    fark = {r["id"] for r in form if r["simplified"] != veri[r["id"]]["simplified"]}
    assert fark == {"M1900","M1793"} == {r["id"] for r in takip}
    for r in takip:
        assert r["simplified"] == veri[r["id"]]["simplified"]


@pytest.mark.parametrize("alan", ["id", "eski_hedef", "sira", "kaynak", "karar", "gerekce"])
def test_karar_tahrif_edilirse_paketleme_durur(alan):
    kararlar = inceleme.oku(inceleme.KARARLAR.read_bytes())
    kararlar[0][alan] = ""
    with pytest.raises(ValueError):
        inceleme.uygula((paket.TABAN / "egitim.csv").read_bytes(), kararlar)


@pytest.mark.parametrize("a,b,c", [
    ("Dosya vakit geçirmeksizin gönderilir.", "Dosya hemen gönderilir.", "Dosya gönderilir."),
    ("Para gecikme olmaksızın iade edilir.", "Para gecikmeden iade edilir.", "Para daha sonra iade edilir."),
    ("Talep üzerine belge verilir.", "İstenirse belge verilir.", "Belge verilir."),
    ("Şikâyet üzerine dava açılır.", "Şikâyet edilirse dava açılır.", "Dava açılır."),
    ("Kişinin kastının varlığı aranır.", "Kişinin kastı aranır.", "Kişinin ihmali aranır."),
    ("Aksi kararlaştırılmamışsa bedel ödenir.", "Başka türlü kararlaştırılmamışsa bedel ödenir.", "Bedel ödenir."),
    ("Uzlaşma mümkün değil ise dava açılır.", "Uzlaşma mümkün değilse dava açılır.", "Uzlaşma mümkünse dava açılır."),
    ("İki yılın geçmesiyle hak düşer.", "İki yıl geçince hak düşer.", "İki ay geçince hak düşer."),
    ("Özel hükümler saklıdır.", "Özel kurallar geçerli kalır.", "Özel kurallar kaldırılır."),
    ("Ömür boyu hapis cezası verilir.", "Müebbet hapis cezası verilir.", "Hapis cezası verilir."),
])
def test_esdeger_ile_kayip_ayrilir(a,b,c):
    assert not satir(a,b,(1,1,0,0))["kritik"]
    assert satir(a,c,(1,1,0,0))["kritik"]


def test_omur_boyu_bakim_hapis_degil():
    assert not satir("Ölünceye kadar bakım sağlanır.", "Ömür boyu bakım sağlanır.", (1,1,0,0))["kritik"]
