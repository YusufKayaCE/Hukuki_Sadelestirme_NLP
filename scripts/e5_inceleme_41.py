"""V9'daki 51 uyarının kararlarını uygula ve V10'u yeniden ölç."""
import argparse
from collections import Counter
import hashlib
import json
import sys

if __package__:
    from .e5_inceleme_39 import KOK, E5, oku
    from .e5_inceleme_40 import yaz
else:
    from e5_inceleme_39 import KOK, E5, oku
    from e5_inceleme_40 import yaz

DIZIN = E5 / "inceleme_41"
KARARLAR = DIZIN / "kararlar.csv"
FORM = E5 / "inceleme_39/inceleme_51.csv"
TABAN = "6a1f1ec7d7de7de6104f58b775f5feeaf367bc0e71e3afc408db17b555337acf"
SINIFLAR = {"Anlam kaybı": 2, "Belirsizlik": 10, "Eşdeğer": 39}


def uygula(ham, kararlar):
    """Yalnız doğrulanmış V9 eğitim satırlarının hedefini ve düzeltme işaretini güncelle."""
    if hashlib.sha256(ham).hexdigest() != TABAN:
        raise ValueError("41. aşamanın V9 eğitim verisi değişmiş.")
    veri = oku(ham)
    dizin = {d["id"]: d for d in veri}
    form = oku(FORM.read_bytes())
    if (len(form) != 51 or len({r["id"] for r in kararlar}) != 51
            or Counter(r["sinif"] for r in kararlar) != SINIFLAR):
        raise ValueError("Eksik, yinelenen veya sınıfı değişmiş karar.")
    for i, (f, r) in enumerate(zip(form, kararlar, strict=True), 1):
        k = r["id"]
        d = dizin.get(k)
        if (not d or str(i) != r["no"] or f["id"] != k
                or any(d[x] != r[x] or f[x] != r[x] for x in ("kanun", "madde"))
                or not d["original"] == f["kaynak"] == r["kaynak"]
                or not d["simplified"] == f["aday"] == r["v9_hedef"]):
            raise ValueError(f"Form, V9 veya karar eşleşmiyor {k}")
        hedef = r["son_hedef"]
        fark = hedef != d["simplified"]
        if (not hedef.strip() or hedef == d["original"] or not r["gerekce"].strip() or not r["v9_uyari"]
                or fark != (r["sinif"] != "Eşdeğer") or r["karar"] != ("düzelt" if fark else "koru")
                or (fark and (r["son_uyari"] or r["son_inceleme"])) or r["nli_risk"] != "0"):
            raise ValueError(f"Tutarsız karar {k}")
        if fark:
            d.update(simplified=hedef, duzeltildi="1")
    if len({r["simplified"] for r in veri}) != len(veri):
        raise ValueError("Yinelenen eğitim hedefi.")
    return yaz(veri)


def denetle(nli=False):
    from scripts import e5_paketle as p
    from scripts.e5_v9_kurallari import secim
    from src.nli import satir, yerel_nli, riskli
    from src.sade_filtreler import atesman, kopya_orani
    from src.son_koruma import riskler
    from src.uretim_koruma import riskler as uretim

    once, sonra = (p.oku(E5 / v / "E5_deney.zip") for v in ("deney_v9", "deney_v10"))
    egitim, dogrulama = "e5_veri/egitim.csv", "e5_veri/dogrulama.csv"
    kararlar = oku(KARARLAR.read_bytes())
    if uygula(once[egitim], kararlar) != sonra[egitim] or once[dogrulama] != sonra[dogrulama]:
        raise ValueError("Paket verisi kararlardan farklı.")
    p.veri_denetle(sonra)
    model = yerel_nli() if nli else None
    eski = secim().satir

    def neden(fn, a, b):
        ac = {}
        # Kural bayrakları NLI'dan bağımsızdır. NLI aşağıda ayrıca sınanır.
        z = fn(a, b, (1, 1, 0, 0), aciklama=ac)
        if bool(z["kritik"]) != bool(ac["kritik_neden"]):
            raise ValueError("Kritik bayrağı açıklamayla uyuşmuyor.")
        return ac["kritik_neden"], ac["inceleme"]

    for r in kararlar:
        k, a, b, h = (r[x] for x in ("id", "kaynak", "v9_hedef", "son_hedef"))
        if (neden(eski, a, b)[0] != r["v9_uyari"]
                or neden(satir, a, b)[0] != r["eski_hedef_yeni_kural"]
                or neden(satir, a, h) != (r["son_uyari"], r["son_inceleme"])
                or round(atesman(h) - atesman(a), 2) != float(r["atesman_fark"])
                or round(kopya_orani(a, h), 4) != float(r["kopya"])):
            raise ValueError(f"Ölçüm tutarsız {k}")
        for metin, alan in ((b, "v9_nli"), (h, "son_nli")):
            z = json.loads(r[alan])
            if len(z) != 4 or any(not 0 <= v <= 1 for v in z) or riskli(z):
                raise ValueError(f"NLI kaydı geçersiz {k}")
            if model:
                gercek = model(a, metin)
                if riskli(gercek) or max(abs(x-y) for x, y in zip(z, gercek, strict=True)) > .0001:
                    raise ValueError(f"NLI ölçümü farklı {k}")
        if b != h and (riskler(a, h) or uretim(a, h) or kopya_orani(a, h) >= .85 or atesman(h) <= atesman(a)):
            raise ValueError(f"Düzeltilen hedefte risk {k}")

    def kritik(fn, ham):
        return {d.get("id", i) for i, d in enumerate(oku(ham), 1)
                if neden(fn, d["original"], d["simplified"])[0]}

    for fn, veri, alan in ((eski, once, "v9_uyari"), (satir, once, "eski_hedef_yeni_kural"),
                           (satir, sonra, "son_uyari")):
        kayit = {r["id"] for r in kararlar if r[alan]}
        if kritik(fn, veri[egitim]) != kayit:
            raise ValueError(f"Tüm veri taraması kararlardan farklı {alan}")
        print(alan, len(kayit))
    val = kritik(eski, once[dogrulama])
    if val != kritik(satir, sonra[dogrulama]):
        raise ValueError("Doğrulama uyarılarının kimlikleri değişti.")
    print("Doğrulama uyarısı", len(val), "NLI yeniden ölçüldü" if nli else "Kayıtlı NLI kullanıldı")


if __name__ == "__main__":
    sys.path.insert(0, str(KOK))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nli", action="store_true")
    denetle(parser.parse_args().nli)
