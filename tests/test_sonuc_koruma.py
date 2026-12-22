import pytest

from scripts.e5_secim import satir
from src.model import anlam_denetimi


@pytest.mark.parametrize("a,b", [
    ("Ceza verilmez.", "Ceza verilir."),
    ("Kişi cezalandırılmaz.", "Kişi cezalandırılabilir."),
    ("Ceza verilmeyebilir.", "Ceza verilmez."),
    ("Hapis cezasına hükmolunabilir.", "Hapis verilir."),
    ("Mahkeme karar verir.", "Mahkeme karar verebilir."),
    ("Kişi başvurabilir.", "Kişi başvurmak zorundadır."),
    ("Başvuru zorunludur.", "Başvuru isteğe bağlıdır."),
    ("Başvuru ihtiyaridir.", "Başvuru zorunludur."),
    ("Borçlu sorumludur.", "Kefil sorumludur."),
    ("Kiracı bedeli öder.", "Kiraya veren bedeli öder."),
    ("Borçlu ödemek zorunda değildir.", "Borçlu ödemek zorundadır."),
    ("Borçlu sorumlu değildir, kefil sorumludur.", "Borçlu sorumludur, kefil sorumlu değildir."),
    ("Borçlu öder, kefil ödemez.", "Kefil öder, borçlu ödemez."),
    ("İşçi başvurabilir, işveren ödemek zorundadır.", "İşçi başvurmak zorundadır, işveren ödeyebilir."),
    ("İşçi başvurabilir, kiracı öder.", "İşçi başvurabilir."),
    ("Girmiyorsa kabul edilir, çıkıyorsa edilmez.", "Giriyorsa kabul edilir, çıkmıyorsa edilmez."),
    ("Gelirse ceza verilir, giderse ceza verilmez.", "Gelirse ceza verilmez, giderse ceza verilir."),
    ("Gelirse ceza verilir, giderse ceza verilir.", "Gelirse ceza verilir."),
    ("Kişi bildirim yapar ve cezalandırılır.", "Kişi bildirim yapar."),
])
def test_sonuc_degistiginde_iki_yolda_da_engelle(a,b):
    assert anlam_denetimi(a,b)
    r = satir(a,b,(1,1,0,0))
    assert r["kritik"] and not r["kip_kapsam"]


@pytest.mark.parametrize("a,b", [
    ("Kişi hakkında cezaya hükmolunmaz.", "Kişiye ceza verilmez."),
    ("Kişi cezalandırılmaz.", "Kişiye ceza verilmez."),
    ("Kişiler cezalandırılırlar.", "Kişilere ceza verilir."),
    ("Hapis cezasına hükmolunabilir.", "Hapis cezası verilebilir."),
    ("Mahkeme süreyi uzatabilir.", "Mahkeme süreyi uzatmaya yetkilidir."),
    ("Borçlu öder, kefil ödemez.", "Kefil ödemez, borçlu öder."),
    ("Geçici işçi, işyerine ve işe ilişkin olmak kaydıyla kusuru ile neden olduğu zarardan, "
     "geçici işçi çalıştıran işverene karşı sorumludur.",
     "Geçici işçi, işyeri ve işle ilgili olmak şartıyla kusuruyla verdiği zarardan "
     "kendisini alan işverene karşı sorumludur."),
])
def test_esdeger_gecer(a,b):
    assert not anlam_denetimi(a,b)
    assert not satir(a,b,(1,1,0,0))["kritik"]
