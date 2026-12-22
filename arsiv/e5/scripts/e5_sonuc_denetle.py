"""Kayıtlı modern doğrulamada kuralları tekrar oynatır. NLI/model çalıştırmaz."""
import csv
from pathlib import Path

from scripts.e5_secim import satir
from src.model import anlam_denetimi
from src.uretim_koruma import riskler

BASE = Path(__file__).resolve().parents[1] / "data/processed/e5_aday"
ONCELIK = {148, 175, 223, 241, 298, 347}


def oku(ad):
    with (BASE / "pilot_analiz_v5" / ad).open(encoding="utf-8-sig", newline="") as f:
        return {int(r["no"]): r for r in csv.DictReader(f) if r.get("tur","val_modern") == "val_modern"}


def main(oncelik=ONCELIK, klasor="sonuc_koruma_v6"):
    kayit = oku("eslesmis_436.csv")
    ref = oku("referans.csv")
    assert len(kayit) == 300 and kayit.keys() == ref.keys()
    sonuc = []
    for no, row in kayit.items():
        assert row["ornek_id"] == ref[no]["ornek_id"]
        for tur in ("v5", "referans"):
            a, b = row["kaynak"], row[tur]
            eski = int(row["v5_kritik"] if tur == "v5" else ref[no]["kritik"])
            detay = {}
            # NLI değerleri kritik kararında kullanılmaz. Puan raporlanmıyor.
            r = satir(a,b,(1,1,0,0),aciklama=detay,uretim_riskleri=riskler(a,b))
            sonuc.append(dict(no=no,tur=tur,oncelik=int(no in oncelik),eski=eski,
                              yeni=r["kritik"],olumsuz=r["olumsuz"],uygulama=anlam_denetimi(a,b),
                              neden=detay["kritik_neden"], inceleme=detay["inceleme"]))
    for tur in ("v5", "referans"):
        grup = [x for x in sonuc if x["tur"] == tur]
        print(tur, {k:sum(bool(x[k]) for x in grup) for k in ("eski","yeni","olumsuz","uygulama")})
        for x in grup:
            if x["eski"] != x["yeni"] or (tur == "v5" and x["oncelik"]):
                print(x["no"], x["eski"], x["yeni"], x["neden"])
    assert {x["no"] for x in sonuc if x["tur"]=="v5" and x["oncelik"] and x["yeni"] and x["uygulama"]} == oncelik
    hedef = BASE / klasor
    hedef.mkdir(exist_ok=True)
    with (hedef / "karsilastirma.csv").open("w", encoding="utf-8-sig", newline="") as f:
        yaz = csv.DictWriter(f, fieldnames=list(sonuc[0]))
        yaz.writeheader()
        yaz.writerows(sonuc)


if __name__ == "__main__":
    main()
