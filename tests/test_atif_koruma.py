"""Sayı kümesi aynı kalan değişimler ve eşdeğer yazımlar."""
import pytest

from scripts.e5_secim import satir
from src.anlam_koruma import ek_denetim, _sira_atiflari, kucuk
from src.model import anlam_denetimi

NLI = (1,1,0,0)


@pytest.mark.parametrize("a,b", [
    ("66 ncı, 68 inci ve 73 üncü maddeler", "68 inci, 66 ncı ve 73 üncü maddeler"),
    ("202 ilâ 205 inci maddeler", "202 ve 205 inci maddeler"),
    ("61. madde ile 61. madde", "61. madde"),
    ("17 nci maddenin altıncı fıkrası", "6 ncı maddenin 17 nci fıkrası"),
    ("TCK m. 61/2 ve CMK m. 223/3", "TCK m. 61/3 ve CMK m. 223/2"),
    ("TCK 61 ve CMK 223", "TCK 223 ve CMK 61"),
    ("TCK m. 61 uygulanır.", "CMK m. 61 uygulanır."),
    ("23/2/1995 tarihli 4077 sayılı Kanun", "23/2/1995 tarihli 4077. madde"),
    ("03/04/2020 günü", "04/03/2020 günü"),
    ("3 Nisan 2020 günü", "3 Mayıs 2020 günü"),
    ("1.2.2020 tarihinden önce", "1.2.2020 tarihinden sonra"),
    ("Tebliğden itibaren on gün içinde", "Tefhimden itibaren on gün içinde"),
    ("Tebliğden 10 gün sonra", "İlandan 10 gün sonra"),
    ("Yargıtay 1. Hukuk Dairesi", "Yargıtay 1. Ceza Dairesi"),
    ("İlandan itibaren 15 gün", "İlandan önce 15 gün"),
    ("En az beş kişi", "En çok beş kişi"),
    ("Beşten fazla üye", "Beşten az üye"),
    ("Üç ayın geçmesi", "Üç yıl geçmesi"),
    ("En geç 3 iş günü", "En erken 3 iş günü"),
    ("En az 2 ayın geçmesi", "2 ay geçmesi"),
    ("İki gün önce", "İki gün sonra"),
    ("Dört güne kadar", "Dört günden sonra"),
    ("%10 kesinti, 20 TL ödeme", "%20 kesinti, 10 TL ödeme"),
    ("10 TL ve 20 dolar", "20 TL ve 10 dolar"),
    ("%10 faiz ve %20 kesinti", "%20 faiz ve %10 kesinti"),
    ("En az 100 TL ve en çok 500 TL", "En çok 100 TL ve en az 500 TL"),
    ("İlk derece mahkemesi", "İkinci derece mahkemesi"),
    ("Bölge adliye mahkemesi", "Bölge idare mahkemesi"),
    ("İlk derece mahkemesi için istinaf, bölge adliye mahkemesi için temyiz.",
     "İlk derece mahkemesi için temyiz, bölge adliye mahkemesi için istinaf."),
    ("Yargıtay inceler.", "Danıştay inceler."),
])
def test_kritik(a,b):
    assert anlam_denetimi(a,b)
    r = satir(a,b,NLI)
    assert r["kritik"] and not r["sayi_sure"]


@pytest.mark.parametrize("a,b", [
    ("66 ncı, 68 inci ve 73 üncü maddeler", "66., 68. ve 73. maddeler"),
    ("202 ilâ 205 inci maddeler", "202–205. maddeler"),
    ("Birinci fıkranın ikinci bendi", "1. fıkranın 2. bendi"),
    ("TCK m. 61/2 uygulanır.", "Türk Ceza Kanununun 61 inci maddesinin ikinci fıkrası uygulanır."),
    ("23/2/1995 tarihli 4077 sayılı Kanun", "23 Şubat 1995 günlü 4077 sayılı Kanun"),
    ("01.02.2020 günü", "1/2/2020 günü"),
    ("2020-02-01 günü", "1 Şubat 2020 günü"),
    ("Üç ayın geçmesi", "3 ay geçmesi"),
    ("En fazla 4 gün", "Azamî dört gün"),
    ("Bir yıldan daha uzun", "Bir yıldan uzun"),
    ("Üçten fazla hakem", "Üçten çok hakem"),
    ("Yüzde on beş", "%15"),
    ("Yüzbin Türk lirası", "100.000 TL"),
    ("İlk derece mahkemesi", "Birinci derece mahkemesi"),
    ("İlk derece mahkemesi", "1 inci derece mahkemesi"),
    ("Tebliğden itibaren 15 gün içinde", "Tebliğden başlayarak on beş gün içerisinde"),
])
def test_esdeger(a,b):
    assert not anlam_denetimi(a,b)
    assert not satir(a,b,NLI)["kritik"]


def test_birlikte_sarti():
    a = "Temyize ancak hükümle birlikte başvurulabilir."
    b = "Temyize başvurulabilir."
    assert any("birlikte" in x for x in ek_denetim(a,b)[0])
    assert anlam_denetimi(a,b)


def test_kanun_madde_fikra():
    assert _sira_atiflari(kucuk("6331 sayılı Kanunun 17 nci maddesinin altıncı fıkrası")) == [
        ("6331","sayılı"), ("17","madde"), ("6","fıkra")]
