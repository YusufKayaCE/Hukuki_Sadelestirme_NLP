"""Kapsam değişimlerini önceki üretimden bağımsız, karşıt örneklerle sına."""
import pytest

from scripts.e5_secim import satir
from src.model import _hukumler, anlam_denetimi, LegalTextSimplifier
from src.uretim_koruma import riskler
from src.anlam_koruma import ek_denetim, etiketleri_koru


@pytest.mark.parametrize("a,b", [
    ("e) Varsa temsilciye bildirilir.", "e) Temsilciye bildirilir."),
    ("(1) a) Kimlik, b) belge sunulur.", "(1) a) Kimlik, b) belge."),
    ("( 2) Ancak a) eğitim, b) çalışma istenebilir.",
     "(2) a) eğitim, b) çalışma istenebilir."),
    ("a) Borçlu delil sunar, b) alacaklı itiraz eder.",
     "a) Alacaklı delil sunar, b) borçlu itiraz eder."),
    ("a) Eğitim, b) çalışma için mahkemece karar verilebilir.",
     "a) Eğitim, b) çalışma için karar verilebilir."),
    ("Tanığa dinlenmeden önce a) hakları, b) görevleri anlatılır.",
     "Tanığa a) hakları, b) görevleri dinlenmeden önce anlatılır."),
    ("Ancak a) zarar, b) ihtiyaç hâlinde istenebilir.",
     "a) zarar, b) ihtiyaç hâlinde istenebilir."),
    ("Kişi a) kimlik, b) belge sunar.", "Kişi a) kimlik, b) belge."),
    ("Kişi a) kimlik, b) belge sunar.", "Kişi a) kimlik. b) belge sunar."),
    ("Kişi a) kimlik, b) belge sunabilir.", "Kişi a) kimlik, b) belge sunar."),
    ("Kişi a) kimlik, b) belge sunar.", "Kişi a) kimlik, b) belge sunmaz."),
    ("a) Kiracı hariç herkes, b) işçiler başvurabilir.",
     "a) Herkes, b) kiracı hariç işçiler başvurabilir."),
    ("a) Kiracı hariç herkes, b) işçi hariç herkes başvurabilir.",
     "a) İşçi hariç herkes, b) kiracı hariç herkes başvurabilir."),
    ("a) Gelirse işçi, b) giderse işveren öder.",
     "a) Giderse işçi, b) gelirse işveren öder."),
    ("a) Borçlu öderse, b) kefil onaylarsa mahkeme karar verir.",
     "a) Borçlu öder, b) kefil onaylarsa mahkeme karar verir."),
    ("a) Kimlik veya pasaport, b) dilekçe sunulur.",
     "a) Kimlik ve pasaport, b) dilekçe sunulur."),
    ("a) İşçi başvurabilir. b) İşveren öder.",
     "a) İşçi başvurur. b) İşveren ödeyebilir."),
    ("a) Talep üzerine inceleme yapılır. b) Dosya kapanır.",
     "a) İnceleme yapılır. b) Talep üzerine dosya kapanır."),
    ("Kiracı hariç herkes bildirir; işçiler bekler.",
     "Herkes bildirir; kiracı hariç işçiler bekler."),
    ("Koşullar: 1. talep üzerine inceleme, 2. karar verilir.",
     "Koşullar: 1. inceleme, 2. talep üzerine karar verilir."),
])
def test_kapsam_engeli(a,b):
    assert riskler(a,b)
    assert ek_denetim(a,b)[0]
    assert anlam_denetimi(a,b)
    assert satir(a,b,(1,1,0,0))["kritik"]


@pytest.mark.parametrize("a,b", [
    ("Kişi a) kimlik, b) belge sunar.", "Kişi sunar: a) kimlik, b) belge."),
    ("Kişi a) kimlik veya pasaport, b) belge sunar.",
     "Kişi a) kimlik ya da pasaport, b) belge sunar."),
    ("Ekler a) ad, b) adres.", "Ekler (a) isim, (b) adres."),
    ("(1) a) Kimlik, b) belge sunulur.", "(1) a) Kimlik, b) evrak sunulur."),
    ("Karar ( 6) Başvuru yapılır.", "Karar (6) Başvuru yapılır."),
    ("Mahkeme 15. madde uyarınca karar verir.", "Mahkeme 15. maddeye göre karar verir."),
])
def test_anlami_koruyan(a,b):
    assert not anlam_denetimi(a,b)
    assert not satir(a,b,(1,1,0,0))["kritik"]


def test_etiket_yazimi_kaynaktan_eksik_etiket_tamamlanmaz():
    kaynak = "( 6) Liste (a) belge, (ç) imza."
    assert etiketleri_koru(kaynak, "(6) Ekler a) belge, ç) imza.") == "( 6) Ekler (a) belge, (ç) imza."
    eksik = "(6) Ekler ç) imza."
    assert etiketleri_koru(kaynak, eksik) == eksik


def test_bagimli_liste_tek_girdi_bagimsiz_bentler_ayri():
    assert _hukumler("Giriş. ç) Hakem seçilir. d) Karar kesindir.") == [
        "Giriş.", "ç) Hakem seçilir.", "d) Karar kesindir."]
    s = "Ancak a) zarar, b) ihtiyaç hâlinde istenebilir."
    assert _hukumler(s) == [s]
    assert _hukumler(s.replace(", ", ",\n\n")) == [s]


def test_birlestirme_sonrasi_kapsami_yeniden_denetle():
    m = LegalTextSimplifier.__new__(LegalTextSimplifier)
    s = "a) Kimlik, b) belge sunulur."
    def uret(xs, **kwargs):
        assert xs == [s]
        return ["a) Kimlik, b) belge."]
    m.simplify_batch = uret
    assert m.simplify_sentencewise([s]) == [s]
