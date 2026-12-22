"""Sabit V5 ve referans metinlerini denetler. Eğitim çiftlerine yalnız uyarı yazar."""
import csv

from scripts.e5_sonuc_denetle import BASE, main as tara, oku
from scripts.e5_secim import satir
from src.anlam_koruma import _atif_riskleri, ek_denetim, kucuk
from src.model import anlam_denetimi

DIZIN = "deney_v3/atif_denetimi"
ONCELIK = {159,248,314,326,348,380}
# Çıktı dosyaları yapay örnekleri gerçek pilot kayıtlarından ayrı tutar.
DENE = [
    (159, "202 ilâ 205", "205 ilâ 202"),
    (159, "202 ilâ 205", "202 ve 205"),
    (248, "23/2/1995", "2/23/1995"),
    (248, "4077 sayılı", "4077 nci madde"),
    (314, "Türk Ceza Kanununun", "Türk Borçlar Kanununun"),
    (314, "61 inci maddesi", "61 inci fıkrası"),
    (326, "66 ncı, 68 inci", "68 inci, 66 ncı"),
    (326, "66 ncı, 68 inci", "66 ncı, 66 ncı, 68 inci"),
    (348, "İlk derece", "İkinci derece"),
    (348, "bölge adliye", "bölge idare"),
    (348, "ancak hükümle birlikte ", ""),
    (380, "dört güne kadar", "en az dört gün"),
    (380, "derhâl ", ""),
    (230, "öğrenilmesinden", "tebliğinden"),
]


def yaz(ad, alanlar, satirlar):
    with (BASE/DIZIN/ad).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(satirlar)


def main():
    tara(ONCELIK,DIZIN)
    kaynak = oku("eslesmis_436.csv")
    deneme = []
    for no, eski, yeni in DENE:
        a = kaynak[no]["kaynak"]
        assert a.count(eski) == 1, (no,eski)
        b = a.replace(eski,yeni)
        neden = anlam_denetimi(a,b)
        kritik = satir(a,b,(1,1,0,0))["kritik"]
        deneme.append(dict(no=no,eski=eski,yeni=yeni,uygulama=neden,secim=kritik,
                           kurallar=" | ".join(ek_denetim(a,b)[0])))
    yaz("yapay_bozmalar.csv",list(deneme[0]),deneme)
    assert all(x["uygulama"] and x["secim"] for x in deneme)
    print("Yapay bozma denemeleri geçti",len(deneme))
    uyari = []
    with (BASE/"deney_v3/egitim.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            a,b = r["original"],r["simplified"]
            risk = list(_atif_riskleri(kucuk(a),kucuk(b)))
            if risk:
                uyari.append(dict(id=r["id"],neden=" | ".join(risk),kaynak=a,hedef=b))
    yaz("egitim_inceleme.csv",["id","neden","kaynak","hedef"],uyari)
    print("Eğitimde kontrol önerilen çiftler",len(uyari))


if __name__ == "__main__":
    main()
