"""27 editör kararını, değişmez veri alanlarını ve yanlış alarm karşıtlarını doğrula."""
import pytest
from scripts.e5_atif_27 import OLD, OUT, LISTE, oku, sha
from scripts.e5_pilot import BASE
from scripts.e5_secim import satir
from src.anlam_koruma import _atif_riskleri, kucuk, ek_denetim, _sureler
from src.model import anlam_denetimi
from src.uretim_koruma import riskler


def test_surum_ve_kararlar():
    assert BASE == OUT
    eski, yeni = [oku(p/"egitim.csv") for p in (OLD,OUT)]
    karar = {x["id"]:x for x in oku(OUT/"kararlar.csv")}
    assert len(karar)==27 and set(karar)=={r["id"] for r in oku(LISTE)}
    assert len(eski)==len(yeni)==len({x["id"] for x in yeni})==2970
    assert sha(OLD/"dogrulama.csv")==sha(OUT/"dogrulama.csv")
    assert sha(OLD/"esikler.json")==sha(OUT/"esikler.json")
    assert sum(a!=b for a,b in zip(eski,yeni))==15
    for a,b,n in zip(eski,yeni,oku(OUT/"egitim_nli.csv"),strict=True):
        assert a["id"]==b["id"]==n["id"]
        assert min(float(n["ileri"]),float(n["geri"]))>=.25
        assert max(float(n["celiski_kh"]),float(n["celiski_hk"]))<.15
        if a["id"] not in karar:
            assert a==b
            continue
        r=karar[a["id"]]
        assert r["gerekce"] and not (r["atif"] or r["egitim"] or r["ek"])
        assert a["original"]==r["kaynak"] and a["simplified"]==r["once"]
        assert b==(dict(a,simplified=r["sonra"],duzeltildi="1") if r["karar"]=="düzeltildi" else a)
        assert b["simplified"]==r["sonra"]
        assert all(float(n[k])==float(r[v]) for k,v in [
            ("ileri","kaynak_hedef"),("geri","hedef_kaynak"),("celiski_kh","celiski_kh"),("celiski_hk","celiski_hk")])
        x,y=a["original"],r["sonra"]
        assert not anlam_denetimi(x,y)
        assert not satir(x,y,(1,1,0,0),uretim_riskleri=riskler(x,y))["kritik"]


@pytest.mark.parametrize("a,b",[
    ("İki yılı aşkın süre", "İki yıldan uzun süre"),
    ("Birden çoksa", "Birden fazla ise"),
    ("Bildirimde bulunulması tarihinden itibaren beş gün", "Bildirimden itibaren beş gün"),
    ("Yayımlandığı tarihten itibaren üç ay sonra", "Yayımından üç ay sonra"),
    ("İki haftayı geçmemek üzere", "İki haftayı geçemez"),
    ("Onbir saati aşmamak koşulu ile", "Onbir saati geçmemek şartıyla"),
    ("Dört günden aşağı olmamak üzere", "En az dört gün"),
    ("İki yıldan uzun olmamak üzere", "En çok iki yıl"),
    ("On beş dakikadan az olmamak üzere", "En az on beş dakika"),
    ("İstinaf yolu ile ilgili hükümler temyizde de kıyas yoluyla uygulanır.",
     "Temyiz yolunda da istinafla ilgili hükümler kıyas yoluyla uygulanır."),
])
def test_esdeger_sinir_ve_atif(a,b):
    assert not list(_atif_riskleri(kucuk(a), kucuk(b)))
    assert _sureler(kucuk(a))==_sureler(kucuk(b))


@pytest.mark.parametrize("a,b",[
    ("İki yılı aşkın süre", "En az iki yıl"),
    ("Birden çoksa", "Bir ise"),
    ("Bir yıldan fazla olmamak üzere", "En az bir yıl"),
    ("On beş dakikadan az olmamak üzere", "En çok on beş dakika"),
    ("Başvurunun bildiriminden itibaren üç gün", "Başvurunun tebliğinden itibaren üç gün"),
    ("Öğrenildiği tarihten itibaren bir hafta", "Öğrenildiği günden sonra bir hafta"),
    ("Üç ay sonra", "Üç ay önce"),
    ("Her defasında bir günü geçmemek üzere üç gün süreyle", "Her defasında üç günü geçmemek üzere bir gün süreyle"),
    ("İstinaf hükümleri temyizde uygulanır.", "Temyiz hükümleri istinafta uygulanır."),
    ("İlk derece mahkemesi için istinaf, bölge adliye mahkemesi için temyiz.",
     "İlk derece mahkemesi için temyiz, bölge adliye mahkemesi için istinaf."),
    ("İkinci fıkranın üçüncü bendi", "Üçüncü fıkranın ikinci bendi"),
    ("Kişiyi bunlardan bazılarına uymaktan geçici olarak muaf tutabilir.",
     "Kişiyi bunlara uymaktan geçici olarak muaf tutabilir."),
])
def test_gercek_risk(a,b):
    assert anlam_denetimi(a,b)
    assert satir(a,b,(1,1,0,0))["kritik"]


def test_yargitay_kapsami():
    r=next(x for x in oku(OUT/"kararlar.csv") if x["id"]=="E5N_F977ED093B1B")
    assert any("başkan" in x for x in ek_denetim(r["kaynak"],r["once"])[1])
    assert not any("başkan" in x for x in ek_denetim(r["kaynak"],r["sonra"])[1])
