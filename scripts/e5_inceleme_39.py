"""39. aşamanın satır kararlarını uygular. Doğrudan çalıştırıldığında yalnız doğrular."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import sys

KOK = Path(__file__).resolve().parents[1]
E5 = KOK / "data" / "processed" / "e5_aday"
KARARLAR = E5 / "inceleme_39" / "kararlar.csv"
TABAN_OZET = "eae95a28b8f75771f032863bd4edd547dedc6f2a0afdea9ee0bb6de3a1f63c13"


def oku(ham):
    return list(csv.DictReader(io.StringIO(ham.decode("utf-8-sig"), newline="")))


def uygula(ham, kararlar):
    """Yalnız incelenmiş hedefi ve düzeltme işaretini değiştir. Diğer sütunlara dokunma."""
    if hashlib.sha256(ham).hexdigest() != TABAN_OZET:
        raise ValueError("39. aşamanın taban verisi değişmiş.")
    veri = oku(ham)
    ayni = {r["id"]: r for r in kararlar}
    if len(ayni) != len(kararlar) or Counter(r["grup"] for r in kararlar) != {"ilk_156": 156, "ek_7": 7}:
        raise ValueError("İnceleme sayısı veya kimlikler tutarsız.")
    degisen = Counter()
    for i, d in enumerate(veri, 1):
        r = ayni.pop(d["id"], None)
        if r is None:
            continue
        if (str(i), d["original"], d["simplified"], d["kanun"], d["madde"]) != (
                r["sira"], r["kaynak"], r["eski_hedef"], r["kanun"], r["madde"]):
            raise ValueError(f"Karar eski satırla uyuşmuyor {d['id']}")
        yeni = r["son_hedef"]
        fark = yeni != d["simplified"]
        if not yeni.strip() or yeni == d["original"] or not r["gerekce"].strip() or (
                r["karar"] != ("düzelt" if fark else "koru") or (r["sinif"] == "Eşdeğer") == fark):
            raise ValueError(f"Karar ile hedef uyuşmuyor {d['id']}")
        if fark:
            degisen[r["grup"]] += 1
            d.update(simplified=yeni, duzeltildi="1")
    if ayni or degisen != {"ilk_156": 68, "ek_7": 1} or len({d["simplified"] for d in veri}) != len(veri):
        raise ValueError("Bilinmeyen kimlik, yinelenen hedef veya eksik düzeltme.")
    cikti = io.StringIO(newline="")
    w = csv.DictWriter(cikti, fieldnames=list(veri[0]))
    w.writeheader()
    w.writerows(veri)
    return cikti.getvalue().encode("utf-8-sig")


def denetle(nli=False):
    from scripts.e5_v9_kurallari import secim
    from src.nli import yerel_nli
    satir, riskli = secim().satir, secim().riskli
    from src.son_koruma import riskler
    from src.uretim_koruma import riskler as uretim_riskleri
    taraf_kontrolu = secim().ak.taraf_kontrolu
    from src.sade_filtreler import kopya_orani, atesman
    from scripts import e5_paketle as paket

    kararlar = oku(KARARLAR.read_bytes())
    veri = uygula((E5 / "deney_v5" / "egitim.csv").read_bytes(), kararlar)
    if paket.oku(paket.E5 / "deney_v8" / "E5_deney.zip")["e5_veri/egitim.csv"] != veri:
        raise ValueError("Paketin eğitim verisi kararlardan farklı.")
    beklenen = {r["id"]: r for r in kararlar}
    model = yerel_nli() if nli else None
    kalan = 0
    for d in oku(veri):
        k, a, b = d["id"], d["original"], d["simplified"]
        r = beklenen.get(k)
        ac = {}
        # Kritik kural bayrağı NLI'dan bağımsız. Bu geçiş NLI başarısı ölçmez.
        z = satir(a, b, (1, 1, 0, 0), aciklama=ac)
        kalan += z["kritik"]
        if r is None:
            if z["kritik"]:
                raise ValueError(f"İncelenmemiş yeni uyarı {k}")
            continue
        if ac["kritik_neden"] != r["son_kritik"] or ac["inceleme"] != r["son_inceleme"]:
            raise ValueError(f"Denetim kaydı değişmiş {k}")
        if r["karar"] == "düzelt" and (
            z["kritik"] or ac["inceleme"] or riskler(a, b) or uretim_riskleri(a, b)
            or taraf_kontrolu(a, b)[1] or kopya_orani(a, b) >= .85 or atesman(b) <= atesman(a)
        ):
            raise ValueError(f"Düzeltmedeki risk {k}")
        for alan, hedef in (("eski_nli", r["eski_hedef"]), ("son_nli", b)):
            puan = json.loads(r[alan])
            if len(puan) != 4 or not all(0 <= x <= 1 for x in puan) or riskli(puan):
                raise ValueError(f"NLI puanı geçersiz {k}")
            if model:
                gercek = model(a, hedef)
                if riskli(gercek) or max(abs(x-y) for x,y in zip(puan, gercek)) > .0001:
                    raise ValueError(f"NLI ölçümü farklı {k}")
    print(f"{len(kararlar)} inceleme, 69 düzeltme, {kalan} korunmuş kural uyarısı.")
    print("NLI yeniden hesaplandı." if nli else "Kayıtlı NLI puanları kullanıldı.")


if __name__ == "__main__":
    sys.path.insert(0, str(KOK))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nli", action="store_true", help="İncelenen kaynak ve hedefleri yerel NLI ile tekrar ölç.")
    denetle(parser.parse_args().nli)
