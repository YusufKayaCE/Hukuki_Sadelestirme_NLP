"""Arşiv taraması ve ayrı, yapay kapsam bozma deneyi. Model çağırmaz."""
import csv

from scripts.e5_sonuc_denetle import BASE, oku, main as tara
from scripts.e5_secim import satir
from src.anlam_koruma import _bentler, kucuk
from src.model import anlam_denetimi, _hukumler
from src.uretim_koruma import riskler

KLASOR = "bent_koruma_v6"
YAPI = {139,152,154,174,213,219,249,299,318,372,378,428,430}
# Sadece doğrulama metninin bellekteki kopyasını değiştir.
BOZMALAR = [
    (152, "; itiraz edeni giderlere mahkûm eder ve dosyayı Cumhuriyet savcısına gönderir", ""),
    (154, "eğitim gördüğü kurum yetkilileri veya nezdinde çalıştığı kişilerle görüşerek, istişarelerde bulunur;", ""),
    (213, "Denetim süresi içinde;", ""),
    (213, "mahkemece karar verilebilir", "mahkemece karar verilir"),
    (219, "varsa ", ""),
    (249, "seçilecek ise", "seçilir"),
    (299, "engelleyen kimse, bir yıldan üç yıla kadar hapis cezası ile cezalandırılır", "engelleyen kimse"),
    (318, "belgeler okunabilir", "belgeler okunur"),
    (378, "taraflardan birinin talebi üzerine ", ""),
    (378, "olmalarına rağmen", "olmaları nedeniyle"),
    (428, "ancak,", ""),
    (428, "hâllerinde istenebilir", "hâllerinde"),
    (430, "dinlenmeden önce", "dinlendikten sonra"),
    (430, "açık izni olmadan ", ""),
    (430, ", anlatılır", ""),
]


def main():
    tara(YAPI, KLASOR)
    kaynak = oku("eslesmis_436.csv")
    satirlar = []
    for no, aranan, yerine in BOZMALAR:
        a = kaynak[no]["kaynak"]
        assert a.count(aranan) == 1, (no, aranan)
        b = a.replace(aranan, yerine)
        assert _bentler(kucuk(a)) == _bentler(kucuk(b))
        risk = riskler(a,b)
        karar = satir(a,b,(1,1,0,0))
        neden = anlam_denetimi(a,b)
        satirlar.append(dict(no=no, cikarilan=aranan, eklenen=yerine, kaynak_birim=len(_hukumler(a)),
                             uretim=" | ".join(risk), secim=karar["kritik"], uygulama=neden))
        if not (risk and neden and karar["kritik"]):
            print("Kaçan",satirlar[-1])
    with (BASE/KLASOR/"yapay_bozmalar.csv").open("w",encoding="utf-8-sig",newline="") as f:
        yaz = csv.DictWriter(f,fieldnames=list(satirlar[0]))
        yaz.writeheader()
        yaz.writerows(satirlar)
    assert all(x["uretim"] and x["secim"] and x["uygulama"] for x in satirlar)
    print("Kapsam bozma denemeleri geçti",len(satirlar))


if __name__ == "__main__":
    main()
