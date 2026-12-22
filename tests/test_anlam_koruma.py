"""Sabit tahminlerle cümle koruması, geçerli yeniden yazımlar ve arayüz."""
import pytest

from src.model import HybridSimplifier, anlam_denetimi, anlam_uyarilari


@pytest.mark.parametrize("kaynak, onerilen, tur", [
    ("Tutanak a) ad, b) işlem, c) imza içerir.", "Tutanak a) ad, c) imza içerir.", "bent"),
    ("Ekler (a) belge, (b) yazı.", "Ekler (b) yazı, (a) belge.", "bent"),
    ("Liste a) ad, b) adres, ç) süre.", "Liste a) ad, b) , ç) süre.", "bent"),
    ("Liste 1) ad, 2) adres.", "Liste 2) adres, 1) ad.", "bent"),
    ("Liste: 1. ad, 2. adres, 3. imza.", "Liste: 1. ad, 3. imza, 2. adres.", "bent"),
    ("Ekler a) belge, b) yazı.", "Ekler a) belge, b) yazı, b) kayıt.", "bent"),
    ("Üyeler hariç herkes öder.", "Üyeler dahil herkes öder.", "istisna"),
    ("Aksi kararlaştırılmadıkça kiracı öder.", "Kiracı öder.", "istisna"),
    ("Özel hükümler saklıdır.", "Özel hükümler geçerlidir.", "istisna"),
    ("Çocuklar dışında herkes katılır.", "Herkes katılır.", "istisna"),
    ("Kiracı öder.", "Aksi belirtilmedikçe kiracı öder.", "istisna"),
    ("Ödeme 10 gün içinde yapılır.", "Ödeme 10 ay içinde yapılır.", "süre"),
    ("Süre bir yıldır.", "Süre bir aydır.", "süre"),
    ("Süre 1 yıldır.", "Süre 1 aydır.", "süre"),
    ("Süre 1 gündür.", "Süre kaldırıldı.", "süre"),
    ("Bedel 1 TL.", "Bedel ödenir.", "sayı"),
    ("Süre on beş iş günüdür.", "Süre 15 gündür.", "süre"),
    ("Süre en az 15 gündür.", "Süre en çok 15 gündür.", "süre"),
    ("En geç 3 gün önce bildirir.", "En geç 3 gün sonra bildirir.", "süre"),
    ("Ödeme 5 gün içinde yapılır.", "Ödeme 5 gün sonra yapılır.", "süre"),
    ("İlk süre 5 gün, ikinci süre 3 aydır.", "İlk süre 3 gün, ikinci süre 5 aydır.", "süre"),
    ("İtiraz 5 gün, cevap 5 gün içinde verilir.", "İtiraz ve cevap 5 gün içinde verilir.", "süre"),
    ("Bedel 1,5 TL olarak belirlenir.", "Bedel 15 TL olarak belirlenir.", "ondalık"),
    ("Kiracı kiralayana ödeme yapar.", "Kiralayan kiracıya ödeme yapar.", "taraf"),
    ("Alıcı satıcıya bedeli öder.", "Satıcı alıcıya bedeli öder.", "taraf"),
    ("Borçlu öder.", "Alacaklı öder.", "taraf"),
    ("Davacı başvurur.", "Davalı başvurur.", "taraf"),
    ("İşveren işçiye ödeme yapar.", "İşçi işverene ödeme yapar.", "taraf"),
])
def test_riskli_oneri_reddedilir(kaynak, onerilen, tur):
    assert anlam_denetimi(kaynak, onerilen).startswith(tur)


@pytest.mark.parametrize("kaynak, onerilen", [
    ("Ekler a) belge, b) yazı.", "Ekler (a) belge, (b) yazı."),
    ("Yetişkinler hariç herkes katılır.", "Yetişkinler dışında herkes katılır."),
    ("İstisnai durumlar dışında ödenir.", "İstisnalar dışında ödenir."),
    ("Karar bağlanmamış ise iade edilir.", "Karar bağlanmamışsa geri verilir."),
    ("Kimliğin belirlenememesi halinde bildirilir.", "Kimlik saptanmazsa bildirilir."),
    ("Aksi hâlde başvurulur.", "Aksi durumda başvurulur."),
    ("Ödeme on beş gün içinde yapılır.", "Ödeme 15 gün içerisinde yapılır."),
    ("Bildirim onbeş gün önce yapılır.", "Bildirim 15 gün evvel yapılır."),
    ("En fazla 5 iş günü bekler.", "Azami 5 iş günü bekler."),
    ("İki hafta içinde öder.", "2 haftada öder."),
    ("Yirmi yıl geçtikten sonra biter.", "20 sene sonra biter."),
    ("Bir ay içinde bildirir.", "1 ay içinde bildirir."),
    ("Bir iş günü bekler.", "1 iş günü bekler."),
    ("Bedel 1.500 TL olarak belirlenir.", "Bedel 1500 TL olarak belirlenir."),
    ("Kiracı kiralayana ödeme yapar.", "Kiraya verene kiracı ödeme yapar."),
    ("Satıcı alıcıya bildirir.", "Alıcıya satıcı tarafından bildirilir."),
    ("İşveren, işçiye ödeme yapar.", "İşveren işçiye öder."),
])
def test_gecerli_bicimler_korunur(kaynak, onerilen):
    assert anlam_denetimi(kaynak, onerilen) == ""
    assert "taraf" not in anlam_uyarilari(kaynak, onerilen)


def test_korunan_cumle_ve_taraf_uyarisi_ayri_gosterilir():
    from streamlit.testing.v1 import AppTest

    class Model:
        is_loaded = True

        def simplify_sentencewise(self, xs, **kwargs):
            return ["Liste a) ad, c) imza.", "O bedeli öder."]

    liste = "Liste a) ad, b) adres, c) imza."
    sonuc = HybridSimplifier(simplifier=Model()).simplify(liste + " Kiracı bedeli öder.")
    ilk, ikinci = sonuc["sentence_details"]
    assert ilk["status"] == "korundu" and ilk["model_output"] != liste
    assert ilk["warnings"] == {} and ilk["dropped"] == []
    assert ikinci["warnings"] == {"taraf": ["kiracı"]}
    assert sonuc["simplified_text"] == liste + " O bedeli öder."

    at = AppTest.from_file("app.py", default_timeout=30)
    for anahtar in ("simplified_text", "sentence_details"):
        at.session_state[anahtar] = sonuc[anahtar]
    at.session_state["is_fallback"] = False
    at.run()
    assert not at.exception
    assert any("bent" in w.value and "özgün" in w.value for w in at.warning)
    assert any("2. cümle" in w.value and "kiracı" in w.value for w in at.warning)
    tablo = next(m.value for m in at.markdown if "<table class='fark-tablo'>" in m.value)
    assert "bent" in tablo and "Taraf" in tablo and "kiracı" in tablo
