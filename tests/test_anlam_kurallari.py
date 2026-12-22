"""Olumsuzluk ekleri, karşıt terimler, kurum/kişi değişimi ve boşa ret örnekleri."""
import pytest

from src.model import anlam_denetimi, anlam_uyarilari
from src.sade_filtreler import olumsuz, olumsuzluk_farkli
from src.son_koruma import riskler


def reddedildi(a, b):
    return bool(anlam_denetimi(a, b) or riskler(a, b))


@pytest.mark.parametrize("a, b", [
    # Eksik olumsuzluk ekleri
    ("Bu hüküm kiracıya uygulanmayacaktır.", "Bu kural kiracıya uygulanacaktır."),
    ("Bu hükmün kiracıya uygulanmayacağı kabul edilir.", "Bu kuralın kiracıya uygulanacağı kabul edilir."),
    ("Borçlu borcunu ödemeyip kaçarsa sorumlu olur.", "Borçlu borcunu ödeyip kaçarsa sorumlu olur."),
    ("Taraflar anlaşamayınca mahkeme karar verir.", "Taraflar anlaşınca mahkeme karar verir."),
    ("Hâkim ceza vermeyebilir.", "Hâkim ceza verebilir."),
    ("Kiracı bu yeri başkasına kiralamasın.", "Kiracı bu yeri başkasına kiralasın."),
    # Aynı sayıda olumsuzluk, yer değiştirmiş fiil
    ("Dava açılamaz ancak itiraz edilir.", "Dava açılır ancak itiraz edilemez."),
    # Karşıt terimler ve zaman
    ("Davanın reddine karar verildi.", "Davanın kabulüne karar verildi."),
    ("Kira bedeli her ayın sonunda ödenir.", "Kira bedeli her ayın başında ödenir."),
    ("Sözleşme feshedilir.", "Sözleşme iptal edilir."),
    ("Taşınır mallar satılır.", "Taşınmaz mallar satılır."),
    ("Şirketin kurulduğu tarihte ortak olanlar sorumludur.", "Şirket kurulduktan sonra ortak olanlar sorumludur."),
    ("Mal, alıcıya teslim edilinceye kadar satıcının sorumluluğundadır.",
     "Mal, alıcıya teslim edildikten sonra satıcının sorumluluğundadır."),
    ("Dava, zararın öğrenildiği tarihten itibaren açılır.", "Dava, zararın doğduğu tarihten itibaren açılır."),
    ("Mirasçılar terekenin borçlarından müteselsilen sorumludur.",
     "Mirasçılar terekenin borçlarından kendi payları oranında sorumludur."),
    # Kurum ve kişiler
    ("Hâkim tanığı dinler.", "Savcı tanığı dinler."),
    ("Vasi, vesayet altındaki kişinin mallarını yönetir.", "Vesayet altındaki kişi, vasinin mallarını yönetir."),
    ("Yönetim kurulu, genel kurulu toplantıya çağırır.", "Genel kurul, yönetim kurulunu toplantıya çağırır."),
])
def test_anlam_degisikligi_reddedilir(a, b):
    assert reddedildi(a, b)


@pytest.mark.parametrize("a, b", [
    ("Türk Medeni Kanunu hükümleri uygulanır.", "TMK hükümleri uygulanır."),
    ("Yoksulluğa düşecek taraf nafaka isteyebilir.", "Geçim sıkıntısına düşecek taraf nafaka isteyebilir."),
    ("Sözleşme yazılı şekilde yapılmadıkça geçerli olmaz.", "Sözleşme yalnızca yazılı yapılırsa geçerli olur."),
    ("Bu durum zarara yol açabilir.", "Bu durumun zarara yol açma ihtimali vardır."),
    ("Taraflar arasında ihtilaf çıkarsa mahkeme karar verir.", "Taraflar arasında anlaşmazlık çıkarsa mahkeme karar verir."),
    ("Gayrimenkul alıcıya devredilir.", "Taşınmaz alıcıya devredilir."),
    ("Hiçbir kimse bu hakkı devredemez.", "Kimse bu hakkı devredemez."),
    ("İşin verilmesinden önce bedel bildirilir.", "İş verilmeden önce bedel bildirilir."),
    ("Bu maddeye göre çıkan kararlar kesinleşmeden infaz edilemez.", "Bu maddeye göre çıkan kararlar kesinleşmeden önce uygulanamaz."),
    ("Bu dönemin başlangıcından bitimine kadar kira ödenir.", "Bu dönemin başından sonuna kadar kira ödenir."),
    ("Kanunen yasak olmıyan işler yapılabilir.", "Kanunen yasak olmayan işler yapılabilir."),
    ("Süre, tebliğ tarihinden itibaren iki haftadır.", "Süre, tebliğden sonra başlayarak iki haftadır."),
])
def test_dogru_sadelestirme_reddedilmez(a, b):
    assert not reddedildi(a, b)


def test_cift_olumsuz_yalniz_kosul_korunursa_acilir():
    a = "Sözleşme yazılı şekilde yapılmadıkça geçerli olmaz."
    assert reddedildi(a, "Sözleşme yazılı yapılırsa geçerli olur.")
    assert reddedildi(a, "Sözleşme yalnızca yazılı yapılmazsa geçerli olur.")


@pytest.mark.parametrize("sozcuk", ["medeni", "yoksul", "yoksun", "mezat", "tamama", "yoklama", "ramazan", "sözleşmedir",
                                    "çalışmadır", "hükmeden", "üstlenmeyi", "namazı"])
def test_benzer_sozcukler_olumsuz_degil(sozcuk):
    assert olumsuz(f"Bu {sozcuk} ile ilgilidir.") == 0


@pytest.mark.parametrize("sozcuk", ["bulunamaz", "hükmedilmeden", "tamamlanmamış", "yapmasın", "yasağı", "alınamayacağı"])
def test_olumsuz_sozcukler(sozcuk):
    assert olumsuz(f"Bu {sozcuk} ile ilgilidir.") == 1


def test_yuklemsiz_sozcuk_ters_donmeyi_gizlemez():
    assert olumsuzluk_farkli("Uyuşmazlık hâlinde bu hüküm uygulanmaz.", "Anlaşmazlık hâlinde bu hüküm uygulanır.")
    assert olumsuzluk_farkli("Hiçbir kimse dava açamaz.", "Herkes dava açabilir.")


def test_baglac_ve_eksik_ek_yalniz_uyarir():
    a, b = "Kişi ve tüzel kişiler başvurabilir.", "Kişi veya tüzel kişiler başvurabilir."
    assert not reddedildi(a, b) and "bağlaç — kişi ve tüzel" in anlam_uyarilari(a, b)["inceleme"]
    a = "Bu hükmün kiracıya uygulanmayacağı kabul edilir."
    b = "Bu kural kiracıya uygulanmayacağı kabul edilir."
    assert not reddedildi(a, b) and anlam_uyarilari(a, b)["inceleme"][0].startswith("dil bilgisi")
    assert not anlam_uyarilari(a, "Bu kuralın kiracıya uygulanmayacağı kabul edilir.")


@pytest.mark.parametrize("a,b", [
    ("Yazılı yapılmadıkça geçerli olmaz.", "Ancak sözlü yapılırsa geçerli olur."),
    ("İtiraz edilmedikçe hüküm uygulanmaz.", "Sadece bedel ödenirse hüküm uygulanır."),
    ("Yazılı yapılmadıkça geçerli olmaz.", "Ancak yazılı yapılırsa geçersiz olur."),
    ("Bu hüküm uygulanmayacaktır ve karar açıklanacaktır.", "Bu hüküm uygulanacaktır ve karar açıklanmayacaktır."),
])
def test_olumsuzluk_ayni_kosul_ve_sonuca_bagli_kalmali(a, b):
    assert reddedildi(a, b)
