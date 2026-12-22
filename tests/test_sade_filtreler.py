"""Sentetik/gerçek veri filtreleri (scripts/sade_filtreler.py): python -m pytest tests -q"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from sade_filtreler import kapsam_kaybi, kip_kaybi, kontrol, kopya_orani, olumsuz, sayilar, terim_kaybi  # noqa: E402
from sade_ornekler import ORNEKLER  # noqa: E402


@pytest.mark.parametrize("metin", [
    "İstek duruşma yapılmadan reddedilir.",
    "Hâkim karar vermeden önce tarafları dinler.",
    "Sözleşmede aksi öngörülmemişse kiracı öder.",
    "Borç ödenmemiş sayılır.",
    "Kiracı kirayı ödemiyorsa ihtar edilir.",
    "Satıcı malı teslim etmiyor.",
])
def test_olumsuzluk_yeni_ekleri_sayar(metin):
    assert olumsuz(metin) == 1


@pytest.mark.parametrize("metin", [
    "Haklı bir mazereti olan taraf süreyi uzatabilir.",
    "Mezkûr maddenin birinci fıkrası uygulanır.",
    "Memur, mezun olduğu okulu bildirir.",
    "Kamudan alınan bedel iade edilir.",
])
def test_olumlu_hukuk_kelimeleri_olumsuzluk_sayilmaz(metin):
    assert olumsuz(metin) == 0


def test_kopya_orani_atif_tokenlarini_saymaz():
    kaynak = "Yargılamanın yenilenmesi, 311 inci maddenin birinci fıkrasının (a) bendinde yazılı hâllerde reddedilir."
    hedef = "311 inci maddenin birinci fıkrasının (a) bendindeki durumlarda istek reddedilir."
    # Atıf dışı hedef sözcükleri: durumlarda, istek, reddedilir -> yalnız "reddedilir" kaynakta var
    assert kopya_orani(kaynak, hedef) == pytest.approx(1 / 3)


def test_kopya_orani_atifsiz_metinde_tum_sozcukleri_sayar():
    assert kopya_orani("Kiracı kirayı öder.", "Kiracı kirayı zamanında öder.") == pytest.approx(3 / 4)


def test_kopya_orani_tek_harfli_sozcukleri_sayar_yalniz_bent_harfini_saymaz():
    # "o" zamiri içerik sözcüğüdür; "(a)" ve "b)" bent harfleridir
    assert kopya_orani("O kişi öder.", "O kişi hemen öder.") == pytest.approx(3 / 4)
    # Atıf dışı hedef sözcükleri: bu, durum, ve, yazılıdır -> kaynakta: bu, yazılıdır
    assert kopya_orani("Bu hâl (a) bendinde yazılıdır.", "Bu durum (a) bendinde ve b) bendinde yazılıdır.") == pytest.approx(2 / 4)


def test_kopya_orani_yalniz_atiftan_olusan_hedef_sifirdir():
    assert kopya_orani("5 inci madde uygulanır.", "5 inci madde") == 0.0


def test_sekiz_few_shot_ornegi_filtreden_gecer():
    assert len(ORNEKLER) == 8
    for kaynak, sade in ORNEKLER:
        assert kontrol(kaynak, sade) == "", kaynak[:50]


KAYNAK = "Fail, iki yıldan beş yıla kadar hapis cezası ile cezalandırılır ve bu hakkını kullanamaz."


@pytest.mark.parametrize("hedef, neden", [
    ("Suçu işleyen kişiye üç yıldan beş yıla kadar hapis cezası verilir ve bu hakkı kullanamaz.", "sayi"),
    ("Suçu işleyen kişiye iki yıldan beş yıla kadar hapis cezası verilir ve bu hakkı kullanabilir.", "olumsuzluk"),
    (KAYNAK, "kopya"),
    ("Sadeleştirilmiş metin: Suçu işleyen kişiye iki yıldan beş yıla kadar hapis verilir, hakkı kullanamaz.", "bicim"),
])
def test_kotu_ciftler_dogru_nedenle_reddedilir(hedef, neden):
    assert kontrol(KAYNAK, hedef) == neden


# Spec S26: hukuk terimleri aynen kalır. Kalite denetiminde bulunan terim hataları.
@pytest.mark.parametrize("kaynak, hedef", [
    ("İntifa hakkı sahibi, malı özenle kullanmakla yükümlüdür.",
     "Kullanım hakkı olan kişi, malı özenle kullanmak zorundadır."),
    ("Vekâletsiz işgören, işi iş sahibinin yararına yürütür.",
     "Vekâletsiz çalışan, işi iş sahibinin yararına yürütür."),
    ("Mirasçı altsoyu yoksa mirası anası ve babası alır.",
     "Mirasçı çocukları yoksa mirası anası ve babası alır."),
    ("Zilyedin hakları saklıdır.", "Malı elinde tutanın hakları korunur."),
    ("Kalan bedel muaccel olur.", "Kalan bedelin ödeme günü gelir."),
    ("Alacaklının hapis hakkı vardır.", "Alacaklının alıkoyma yetkisi vardır."),
])
def test_kaynaktaki_hukuk_terimi_hedefte_yoksa_reddedilir(kaynak, hedef):
    assert terim_kaybi(kaynak, hedef) != []
    assert kontrol(kaynak, hedef) == "terim"


@pytest.mark.parametrize("kaynak, hedef", [
    # Terim çekimli de olsa korunmuş
    ("Zilyet, malı geri isteyebilir.", "Zilyedi olduğu malı geri isteyebilir."),
    ("İntifa hakkı sahibi malı kullanır.", "İntifa hakkına sahip olan kişi malı kullanır."),
    ("Vekâletsiz iş gören özen gösterir.", "Vekâletsiz işgörenin özen göstermesi gerekir."),
    # "Hapis cezası" hapis hakkı terimi değildir
    ("Fail hapis cezası ile cezalandırılır.", "Suçu işleyen kişiye hapis cezası verilir."),
    # Kaynakta terim yoksa kural uygulanmaz
    ("Kiracı kirayı öder.", "Kiracı kirayı zamanında öder."),
])
def test_korunan_ya_da_olmayan_terim_reddedilmez(kaynak, hedef):
    assert terim_kaybi(kaynak, hedef) == []


# Spec S32: genişletilmiş terim listesi (kalite denetimi v3: id 19, 21, 136, 150)
@pytest.mark.parametrize("kaynak, hedef", [
    ("Bağışlayan, sağlararası sonuç doğurmak üzere kazandırma yapar.",
     "Bağışlayan, kişiler arasında sonuç doğuran bir kazandırma yapar."),
    ("Paylar itibarî değerinden yüksek bedelle çıkarılabilir.", "Paylar daha yüksek bir değerle çıkarılabilir."),
    ("Malvarlığı unsurları ayni sermaye olarak konulabilir.", "Malvarlığı unsurları sermaye olarak konulabilir."),
    ("Alacaklının temerrüdü hâlinde borçlu sözleşmeden dönebilir.",
     "Alacaklı borcunu geciktirirse borçlu sözleşmeden dönebilir."),
])
def test_genisletilmis_terimler_korunmazsa_reddedilir(kaynak, hedef):
    assert terim_kaybi(kaynak, hedef) != []


@pytest.mark.parametrize("kaynak, hedef", [
    # Kalite denetiminde doğru sayılan karşılıklar
    ("Mirasbırakanın sağlararası karşılıksız kazandırmaları terekeye eklenir.",
     "Miras bırakanın sağlığında yaptığı karşılıksız kazandırmalar terekeye eklenir."),
    ("Sermayenin toplam itibarî değeri sermayenin yarısını aşamaz.",
     "Sermayenin toplam nominal değeri sermayenin yarısını geçemez."),
])
def test_terimin_izinli_karsiligi_reddedilmez(kaynak, hedef):
    assert terim_kaybi(kaynak, hedef) == []


@pytest.mark.parametrize("kaynak, hedef", [
    # Sıfat/isim biçimindeki "-ebil" kip bildirmez (denetim v3 id 27, v2 id 185)
    ("Değerlerin artmasına yol açabilecek şekilde yalan haber yayan kişi cezalandırılır.",
     "Değerlerin artmasına yol açacak şekilde yalan haber yayan kişi cezalandırılır."),
    ("İletişim sağlayabilen araçlarla yapılan öneri hazır olanlar arasında yapılmış sayılır.",
     "İletişim araçlarıyla yapılan öneri orada bulunanlar arasında yapılmış sayılır."),
    # Sıfat görevindeki "-ebilir" (denetim v3 id 6, v2 id 37)
    ("Tacir durumunu açıkça görülebilir bir şekilde ortaya koymak zorundadır.",
     "Tacir durumunu açıkça görülecek şekilde göstermek zorundadır."),
])
def test_sifat_ve_isim_bicimindeki_ebil_kip_sayilmaz(kaynak, hedef):
    assert kip_kaybi(kaynak, hedef) == []


def test_aleyhine_karsi_ile_korunur():
    assert kapsam_kaybi("Borçlu aleyhine yapılan takip sonuçsuz kalır.",
                        "Borçluya karşı yapılan takip sonuçsuz kalır.") == []


def test_aynı_ile_ayni_karistirilmaz_ve_borclu_temerrudu_sadelesebilir():
    assert terim_kaybi("Aynı hükümler uygulanır.", "Bu kurallar uygulanır.") == []
    # S26 açık izin: temerrüt -> gecikme (alacaklının temerrüdü ayrı terimdir)
    assert terim_kaybi("Borçlu temerrüde düşerse faiz öder.", "Borçlu gecikirse faiz öder.") == []


# Spec S32: kip korunumu (id 111: izin -> zorunluluk; id 191: olumsuzluğun konumu)
@pytest.mark.parametrize("kaynak, hedef", [
    ("Borç, alacaklının önceki yerleşim yerinde ifa edilebilir.",
     "Borç, alacaklının eski yerleşim yerinde ödenir."),
    ("İşveren, gizli bilgileri açıklamamakla yükümlüdür.",
     "İşveren, gizli bilgileri açıklamak zorunda değildir."),
    ("Kiracı, bu giderleri ödemek zorunda değildir.", "Kiracı bu giderleri ödemelidir."),
])
def test_kip_degisirse_reddedilir(kaynak, hedef):
    assert kip_kaybi(kaynak, hedef) != []


@pytest.mark.parametrize("kaynak, hedef", [
    ("Alacaklı, ipoteğin tescilini isteyebilir.", "Alacaklı, ipoteğin tescil edilmesini isteyebilir."),
    ("Alacaklı, ipoteğin tescilini isteyebilir.", "Alacaklı, ipoteğin tescil edilmesini isteme hakkına sahiptir."),
    ("Mahkeme süreyi uzatabilir.", "Mahkeme süreyi uzatmaya yetkilidir."),
    ("Kiracı, bu giderleri ödemekle yükümlü değildir.", "Kiracı bu giderleri ödemek zorunda değildir."),
    ("Satıcı malı teslim etmekle yükümlüdür.", "Satıcı malı teslim etmek zorundadır."),
])
def test_kip_korunursa_reddedilmez(kaynak, hedef):
    assert kip_kaybi(kaynak, hedef) == []


# Spec S32: kapsam sözcükleri (id 16: 'lehine' düşmüş)
@pytest.mark.parametrize("kaynak, hedef", [
    ("Lehine ihtiyati tedbir kararı verilen taraf zararı tazminle yükümlüdür.",
     "İhtiyati tedbir kararı verilen taraf zararı ödemek zorundadır."),
    ("Ceza yalnız faile verilir.", "Ceza faile verilir."),
    ("Süre en az on gündür.", "Süre on gündür."),
    ("Bu giderler hariç bedel ödenir.", "Bedel ödenir."),
])
def test_kapsam_sozcugu_duserse_reddedilir(kaynak, hedef):
    assert kapsam_kaybi(kaynak, hedef) != []


@pytest.mark.parametrize("kaynak, hedef", [
    ("Ceza yalnız faile verilir.", "Ceza sadece faile verilir."),
    ("Süre en az on gündür.", "Süre asgari on gündür."),
    ("Bu giderler hariç bedel ödenir.", "Bu giderler dışında bedel ödenir."),
    ("Kararı lehine verilen taraf öder.", "Kararın yararına verildiği taraf öder."),
    ("Kiracı kirayı öder.", "Kiracı kirayı zamanında öder."),
])
def test_kapsam_sozcugu_karsiligiyla_korunursa_reddedilmez(kaynak, hedef):
    assert kapsam_kaybi(kaynak, hedef) == []


def test_kontrol_yeni_ret_nedenlerini_dondurur():
    assert kontrol("Mahkeme, gerekli gördüğü hâllerde süreyi on gün uzatabilir.",
                   "Mahkeme, gerekli bulduğu durumlarda süreyi on gün uzatır.") == "kip"
    assert kontrol("Ceza, yalnız suçu işleyen kişiye on yıl süreyle uygulanır.",
                   "Ceza, suçu işleyen kişiye on yıl boyunca verilir.") == "kapsam"


@pytest.mark.parametrize("kaynak, hedef", [
    ("onbeş gün içinde tescil edilir.", "on beş gün içinde tescil edilir."),
    ("onsekiz yaşını doldurur.", "18 yaşını doldurur."),
    ("oniki ila yirmidört ay arası", "12 ila 24 ay arası"),
    ("yüzde ikisine kadar", "%2'sine kadar"),
    ("dördüncü fıkra", "4. fıkra"),
    ("iki yüz elli lira", "250 lira"),
    ("sekiz gün içinde inceler ve bu süre içinde bildirir.", "sekiz gün içinde inceler ve sekiz gün içinde bildirir."),
])
def test_sayi_yazimi_degisse_de_ayni_sayilar(kaynak, hedef):
    assert sayilar(kaynak) == sayilar(hedef)


@pytest.mark.parametrize("kaynak, hedef", [
    ("onbeş gün içinde", "on gün içinde"),
    ("beş yıldan oniki yıla kadar", "beş yıldan on yıla kadar"),
    ("yüzde ikisine kadar", "%3'üne kadar"),
])
def test_farkli_sayilar_yakalanir(kaynak, hedef):
    assert sayilar(kaynak) != sayilar(hedef)


@pytest.mark.parametrize("metin", ["Kiracı onu bir yıl kullanır.", "Masanın altında bir kutu var.", "Ona bir ihtar gönderir."])
def test_sayi_olmayan_sozcukler_sayilmaz(metin):
    assert sayilar(metin) == []


@pytest.mark.parametrize("kaynak, hedef", [
    ("Mahkeme üçüncü kişiyi davet eder, gelmeseler dahi karar verir.",
     "Mahkeme üçüncü kişiyi davet edebilir. Gelmese de karar verebilir."),
    ("Bu kişi de üretici sayılır.", "Bu kişi de üretici olabilir."),
])
def test_kaynakta_olmayan_izin_kipi_eklenirse_yakalanir(kaynak, hedef):
    assert "izin_eklenmesi" in kip_kaybi(kaynak, hedef)


@pytest.mark.parametrize("kaynak, hedef", [
    ("Kiracı sözleşmeyi feshetme hakkına sahiptir.", "Kiracı sözleşmeyi feshedebilir."),
    ("İşçi derhâl feshetmeye yetkilidir.", "İşçi hemen feshedebilir."),
    ("Taraflar, ödemenin ertelenebileceğini kararlaştırır.", "Taraflar ödemenin ertelenebileceğine karar verebilir."),
])
def test_kaynakta_izin_karsiligi_varsa_eklenme_sayilmaz(kaynak, hedef):
    assert "izin_eklenmesi" not in kip_kaybi(kaynak, hedef)


@pytest.mark.parametrize("kaynak, hedef, terim", [
    ("Memurun işlediği haksız fiillerden şirket sorumludur.", "Memur haksız bir şey yaparsa şirket sorumludur.", "haksız fiil"),
    ("Davacının açık veya zımni muvafakati olmaksızın.", "Davacı açık veya gizli onay vermeden.", "zımni"),
    ("Ret kararı taraflara resen tebliğ edilir.", "Ret kararı taraflara hemen bildirilir.", "resen"),
    ("Kaydın malikin istemiyle terkin edilmiş olmasına bağlıdır.", "Kaydın malik isteğiyle terk edilmesine bağlıdır.", "terkin"),
])
def test_asama1_terimleri_kaybolursa_yakalanir(kaynak, hedef, terim):
    assert terim in terim_kaybi(kaynak, hedef)


def test_resen_karsiligi_kaynaktaki_dogrudan_ile_karismaz():
    kaynak, hedef = ("Doğrudan dava açılırsa karar taraflara resen tebliğ edilir.",
                     "Doğrudan dava açılırsa karar taraflara hemen bildirilir.")
    assert "resen" in terim_kaybi(kaynak, hedef)


@pytest.mark.parametrize("kaynak, hedef", [
    ("Memurun işlediği haksız fiillerden şirket sorumludur.", "Memur haksız bir fiil işlerse şirket sorumludur."),
    ("Ret kararı taraflara resen tebliğ edilir.", "Ret kararı taraflara kendiliğinden bildirilir."),
    ("Ret kararı taraflara re'sen tebliğ edilir.", "Ret kararı taraflara kendiliğinden bildirilir."),
    ("Kayıt terkin edilir.", "Kayıt silinir."),
    ("Açık veya zımni kabul.", "Açık veya örtülü kabul."),
])
def test_asama1_terim_karsiliklari_kabul_edilir(kaynak, hedef):
    assert terim_kaybi(kaynak, hedef) == []


@pytest.mark.parametrize("kaynak, hedef", [
    ("Taşınırlar, ancak zilyetliğin alacaklıya devri suretiyle rehnedilebilir.",
     "Taşınır mallar zilyetliğin alacaklıya devri yoluyla rehnedilebilir."),
    ("Kaptan, ancak zorunluluk bulunması hâlinde ödünç para almaya yetkilidir.",
     "Kaptan, zorunluluk varsa ödünç para almaya yetkilidir."),
    ("Kaptan, ancak zorunluluk hâlinde gerekli olan miktarda ödünç para almaya yetkilidir.",
     "Kaptan, zorunluluk varsa gerekli olan miktarda ödünç para almaya yetkilidir."),
])
def test_kisitlayici_ancak_duserse_yakalanir(kaynak, hedef):
    assert "ancak" in kapsam_kaybi(kaynak, hedef)


@pytest.mark.parametrize("kaynak, hedef", [
    ("Ancak, kiracı bildirimde bulunur.", "Kiracı bildirimde bulunur."),
    ("Süre geçer. Ancak hâkim uzatabilir.", "Süre geçer. Hâkim uzatabilir."),
    ("Karar alınmış ancak ödeme yapılmamışsa, faiz işler.", "Karar alınmış ama ödeme yapılmamışsa faiz işler."),
    ("Taşınırlar, ancak zilyetliğin devriyle rehnedilebilir.", "Taşınırlar yalnızca zilyetliğin devriyle rehnedilebilir."),
    ("Kazanılması, ancak kaydın terkin edilmiş olmasına bağlıdır.", "Kazanmak için kaydın terkin edilmiş olması gerekir."),
])
def test_baglac_ancak_ve_karsiliklari_kapsam_kaybi_sayilmaz(kaynak, hedef):
    assert "ancak" not in kapsam_kaybi(kaynak, hedef)
