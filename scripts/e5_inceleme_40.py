"""41 öncelikli kayıt ve 100 G5 örneği. İnsan değerlendirmesi ve eski testler sabit kalır."""
import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .e5_inceleme_39 import E5, oku
else:
    from e5_inceleme_39 import E5, oku

DIZIN = E5 / "inceleme_40"
KARARLAR = DIZIN / "kararlar.csv"
REFERANS = DIZIN / "referans_adaylari.csv"
AYRILAN = DIZIN / "ayrilan_egitim.csv"
TABAN = {
    "egitim": "7c3663a83408014e0b5943f3d38c529a7c892dce67a42440117d4f4ce9ff7c08",
    "dogrulama": "6ab5af5af46d0067594929a144596568f56ae0115209e73d0588ed4f9c4131e9",
}


def yaz(veri):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(veri[0]))
    w.writeheader()
    w.writerows(veri)
    return buf.getvalue().encode("utf-8-sig")


def eslestir(kararlar):
    """İlk formlardaki soru ve metinleri esas al. İnsan yanıtlarını kullanma."""
    klasor = E5.parent / "inceleme_listeleri"
    h = oku((klasor / "hukukcu_listesi.csv").read_bytes())
    g = oku((klasor / "tek_hakem_ornek.csv").read_bytes())
    beklenen = [("oncelik", i, t["grup"], t["kimlik"].split()[0] if t["grup"] == "Eğitim çifti"
                 else t["kimlik"], t["ozgun"], t["sade"])
                for i, t in enumerate((x for x in h if x["oncelik"] == "1"), 1)]
    beklenen.extend(("tek_hakem", i, "Eğitim çifti", t["id"], t["original"], t["simplified"])
                    for i, t in enumerate(g, 1))
    if len(kararlar) != len(beklenen) or len({r["kimlik"] for r in kararlar}) != 141 or len(g) != 100:
        raise ValueError("Eksik veya yinelenen karar.")
    for r, s in zip(kararlar, beklenen):
        k = r["kimlik"]
        if (r["grup"], int(r["no"]), r["tur"], k, r["ozgun"], r["form_hedef"]) != s:
            raise ValueError(f"Form ile karar farklı {k}")
        if (r["kaynak"] != r["ozgun"]) != (k == "altin_10"):
            raise ValueError(f"Kaynak uyuşmazlığı {k}")
        once = r["form_hedef"] != r["v8_hedef"]
        fark = r["hedef"] != r["v8_hedef"]
        if (once != (k in {"M1793", "M1900"}) or (r["sinif"] == "V8") != once
                or fark != (r["sinif"] not in {"Koru", "V8"}) or not r["gerekce"].strip()
                or not r["hedef"].strip() or r["hedef"] == r["kaynak"]
                or r["islem"] != ("düzelt" if fark else "V8 düzeltmesini koru" if once else "koru")):
            raise ValueError(f"Tutarsız karar {k}")
    adaylar = [dict(kimlik=r["kimlik"], tur=r["tur"], kanun=r["kanun"], madde=r["madde"],
                    original=r["kaynak"], simplified=r["hedef"])
               for r in kararlar if r["tur"] in {"Altın test çifti", "İnsan testi v2"}]
    if len(adaylar) != 18 or adaylar != oku(REFERANS.read_bytes()):
        raise ValueError("Ayrı tutulan referanslar kararlardan farklı.")


def uygula(dosyalar, kararlar):
    """V8 baytlarına yalnız hedef düzeltmelerini ve kayıtlı dokuz ayırma kararını uygula."""
    eslestir(kararlar)
    secilen = {r["kimlik"]: r for r in kararlar if r["tur"] in {"Eğitim çifti", "Doğrulama çifti"}}
    referans = {(r["kanun"], r["madde"]): r["kimlik"] for r in oku(REFERANS.read_bytes())}
    degisen, ayrilan, sonuc = Counter(), [], {}
    for ad, ozet in TABAN.items():
        yol = f"e5_veri/{ad}.csv"
        if hashlib.sha256(dosyalar[yol]).hexdigest() != ozet:
            raise ValueError(f"V8 tabanı değişmiş {ad}")
        temiz = []
        for i, d in enumerate(oku(dosyalar[yol]), 1):
            k = d.get("id", f"dogrulama {i}")
            r = secilen.pop(k, None)
            ref = referans.get((d["kanun"], d["madde"]))
            if ref:
                if r or ad != "egitim":
                    raise ValueError(f"İnceleme ile referans çakıştı {k}")
                ayrilan.append(dict(d, ayrilan_referans=ref))
                continue
            if r:
                if any(d[x] != r[y] for x, y in (("original", "kaynak"), ("simplified", "v8_hedef"),
                                                 ("kanun", "kanun"), ("madde", "madde"))):
                    raise ValueError(f"Karar V8 ile uyuşmuyor {k}")
                if r["islem"] == "düzelt":
                    d["simplified"] = r["hedef"]
                    degisen[ad] += 1
                    if ad == "egitim":
                        d["duzeltildi"] = "1"
            temiz.append(d)
        if ad == "egitim" and len({r["simplified"] for r in temiz}) != len(temiz):
            raise ValueError("Yinelenen eğitim hedefi.")
        sonuc[yol] = yaz(temiz)
    kayit = oku(AYRILAN.read_bytes())
    if len(ayrilan) != 9 or ayrilan != [{k: v for k, v in r.items() if k != "gerekce"} for r in kayit]:
        raise ValueError("Ayrılan eğitim satırları inceleme kaydıyla uyuşmuyor.")
    if secilen or degisen != {"egitim": 39, "dogrulama": 1}:
        raise ValueError("Karar sayısı veya kimlikler tutarsız.")
    return sonuc


def ikinci_okuma(kararlar):
    """Yeni metinler için karar, puan ve gerekçe göstermeyen insan formları."""
    for grup in ("oncelik", "tek_hakem"):
        veri = [dict(no=r["no"], tur=r["tur"], kimlik=r["kimlik"], ozgun=r["kaynak"], sade=r["hedef"],
                     karar="", duzeltme="", aciklama="") for r in kararlar if r["grup"] == grup]
        yield DIZIN / f"ikinci_okuma_{grup}.csv", yaz(veri)


def denetle(nli=False):
    from scripts import e5_paketle as paket
    from scripts.e5_v9_kurallari import secim
    from src.nli import yerel_nli
    satir, riskli = secim().satir, secim().riskli
    from src.sade_filtreler import atesman, kopya_orani
    from src.son_koruma import riskler
    from src.uretim_koruma import riskler as uretim
    taraf_kontrolu = secim().ak.taraf_kontrolu

    kararlar = oku(KARARLAR.read_bytes())
    eski = paket.oku(E5 / "deney_v8" / "E5_deney.zip")
    yeni = paket.oku(E5 / "deney_v9" / "E5_deney.zip")
    paket.veri_denetle(yeni)
    for ad, b in uygula(eski, kararlar).items():
        if yeni[ad] != b:
            raise ValueError(f"Paket kararlardan farklı {ad}")
    sozluk = json.loads((paket.KOK / "data/legal_dictionary.json").read_text(encoding="utf-8"))
    terim = {t["term"]: t["plain"] + " — " + t["definition"] for t in sozluk["terms"]}
    model = yerel_nli() if nli else None
    sayilar = Counter()
    for r in kararlar:
        k, a, b = r["kimlik"], r["kaynak"], r["hedef"]
        sayilar[r["islem"]] += 1
        if r["tur"] == "Sözlük":
            if terim.get(k) != b:
                raise ValueError(f"Sözlük karardan farklı {k}")
            continue
        z = json.loads(r["son_nli"])
        if nli:
            for x, y, puan in {(a, b, r["son_nli"]), (r["ozgun"], r["form_hedef"], r["form_nli"])}:
                olcum = model(x, y)
                if any(abs(u-v) > .0001 for u, v in zip(olcum, json.loads(puan), strict=True)):
                    raise ValueError(f"NLI değişmiş {k}")
        ac = {}
        satir(a, b, z, aciklama=ac)
        if (ac["kritik_neden"] != r["son_kritik"] or ac["inceleme"] != r["son_inceleme"]
                or int(riskli(z)) != int(r["nli_risk"]) or round(kopya_orani(a, b), 4) != float(r["kopya"])
                or round(atesman(b) - atesman(a), 2) != float(r["atesman_fark"])):
            raise ValueError(f"Denetim kaydı değişmiş {k}")
        if r["tur"] in {"Eğitim çifti", "Doğrulama çifti"} and r["islem"] == "düzelt" and (
            riskli(z) or ac["kritik_neden"] or ac["inceleme"] or riskler(a, b) or uretim(a, b)
            or taraf_kontrolu(a, b)[1] or kopya_orani(a, b) >= .85 or atesman(b) <= atesman(a)
        ):
            raise ValueError(f"Düzeltilen hedefte risk {k}")
    print(dict(sayilar), "NLI yeniden ölçüldü" if nli else "Kayıtlı NLI kullanıldı")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nli", action="store_true", help="Eski ve son çiftlerin puanlarını yeniden hesapla")
    denetle(parser.parse_args().nli)
