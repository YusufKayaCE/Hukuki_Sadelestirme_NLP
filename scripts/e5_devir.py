"""E5 aşama 36 için salt okunur durum kontrolü ve kalan kaynak listesi."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data/processed/e5_aday"
V4, V5 = D / "deney_v4", D / "deney_v5"


def oku(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def kontrol(kosul, mesaj):
    if not kosul:
        raise ValueError(mesaj)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--liste", action="store_true", help="Eksik kaynakları CSV biçiminde stdout'a yaz")
    args = parser.parse_args()
    havuz = oku(D/"genisletme_v1/inceleme.csv")
    eski = oku(V4/"denetim.csv")
    kabul = {x["id"] for x in eski if x["karar"] == "kabul"}
    ayrilan = {x["id"]: x["neden"] for x in eski if x["karar"] == "ayır"}
    aday = {x["id"]: (i, x) for i, x in enumerate(havuz) if x["id"] not in kabul}
    kontrol(len(havuz)==217 and len(aday)==153 and len(kabul)==64 and len(ayrilan)==62
            and ayrilan.keys() <= aday.keys(), "Havuz veya karar sayıları değişmiş")
    kontrol(kabul == {x["id"] for x in oku(V4/"yeni.csv")}, "V4 kabulleri uyuşmuyor")
    kontrol(hashlib.sha256((V4/"egitim.csv").read_bytes()).hexdigest() ==
            "5e1aadd7ee7c969c12a6d6f903542eb590f4c9434178ba8c0d29c646b4733710",
            "V4 eğitim dosyası değişmiş")
    karar = {}
    for path in sorted(V5.glob("tur*.txt")):
        gorulen = set()
        for j, satir in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
            no, notu, hedef = satir.split("|")
            kontrol(no in aday and no not in gorulen and notu.strip() and hedef.strip(),
                    f"{path.name} satır {j} hatalı")
            gorulen.add(no)
            karar[no] = hedef
    eksik = [k for k in aday if k not in karar]
    if args.liste:
        w = csv.writer(sys.stdout, lineterminator="\n")
        w.writerow(["indeks","id","kanun","madde","grup","onceki_uyari","original"])
        for k in eksik:
            i, x = aday[k]
            w.writerow([i,k,x["kanun"],x["madde"],"önceki 62" if k in ayrilan else "ek 91",
                        ayrilan.get(k,""),x["original"]])
        return
    p = V5/"nli_cache.json"
    cache = json.loads(p.read_text(encoding="utf8")) if p.exists() else {}
    hedefler = {k:b for k,b in karar.items() if b != "-"}
    hazir = sum(hashlib.sha256((aday[k][1]["original"]+"\0"+b).encode()).hexdigest()
                in cache for k,b in hedefler.items())
    print(f"V4 tabanı doğrulandı. 153 adayın {len(karar)} tanesi için not var.")
    print(f"Hedef taslağı {len(hedefler)}, doğrudan ayrılan {len(karar)-len(hedefler)}, NLI önbellek eşleşmesi {hazir}.")
    print(f"Eksik {len(eksik)} (önceki 62 içinden {len(set(eksik)&ayrilan.keys())}, ek 91 içinden {len(set(eksik)-ayrilan.keys())}).")
    print("Eksik indeksler", [aday[k][0] for k in eksik])
    print("V5 eğitim dosyası mevcut mu?", (V5/"egitim.csv").exists())


if __name__ == "__main__":
    main()
