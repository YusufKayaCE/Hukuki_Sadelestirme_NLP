"""Güncel koruma kurallarıyla Colab E5 eğitim paketini üretir. 39, 40 ve 41. aşamalardaki satır değişikliklerini uygular, eğitim başlatmaz, ağa bağlanmaz.

  python -X utf8 scripts/e5_paketle.py             data/processed/e5_aday/deney_v10 klasörünü oluşturur
  python -X utf8 scripts/e5_paketle.py --denetle   var olan paketteki kurallar güncel src/ ile aynı mı?

deney_v5 temel alınır. Eğitim hedefleri kararlar.csv ile güncellenir. Kural dosyaları, dosya özetleri ve Drive
klasör adı yenilenir; böylece eski Drive klasöründeki kontrol noktalarıyla karışmaz.
"""
import argparse
from io import BytesIO
import json
import re
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if __package__:
    from . import e5_inceleme_39 as inceleme, e5_inceleme_40 as ikinci, e5_inceleme_41 as son
else:
    import e5_inceleme_39 as inceleme, e5_inceleme_40 as ikinci, e5_inceleme_41 as son

KOK = Path(__file__).resolve().parents[1]
E5 = KOK / "data/processed/e5_aday"
TABAN, HEDEF = E5 / "deney_v5", E5 / "deney_v10"
ESKI_KLASOR, YENI_KLASOR = "e5_deney_v8", "e5_deney_v13"
# Colab'daki adı -> güncel kaynak dosya
KURALLAR = {"sade_filtreler.py": "sade_filtreler.py", "anlam_koruma.py": "anlam_koruma.py",
            "uretim_koruma.py": "uretim_koruma.py", "e5_secim.py": "nli.py",
            # Tek okunabilirlik hesabı (sade_filtreler bunları kullanır)
            "metrics.py": "metrics.py", "preprocessor.py": "preprocessor.py"}


def ozet(b):
    return sha256(b).hexdigest()


def oku(zip_yolu):
    with ZipFile(zip_yolu) as z:
        dosyalar = {n: z.read(n) for n in z.namelist()}
        if len(dosyalar) != len(z.namelist()):
            raise ValueError("Pakette yinelenmiş dosya var.")
    manifest = json.loads(dosyalar["manifest.json"])
    if set(manifest) != set(dosyalar) - {"manifest.json"}:
        raise ValueError("Paket ile manifest dosya listeleri farklı.")
    for ad, beklenen in manifest.items():
        if ozet(dosyalar[ad]) != beklenen:
            raise ValueError(f"{zip_yolu.name} içindeki {ad} bozuk")
    return dosyalar


def guncel_kurallar():
    return {f"e5_veri/{ad}": (KOK / "src" / kaynak).read_bytes() for ad, kaynak in KURALLAR.items()}


def veri_denetle(dosyalar):
    """Paketin kendi CSV baytlarını korunan kümelere ve referans adaylarına karşı denetle."""
    import pandas as pd
    if __package__:
        from .korunan_testler import cakisma, korunan
    else:
        from korunan_testler import cakisma, korunan
    egitim, dogrulama = (
        pd.read_csv(BytesIO(dosyalar[f"e5_veri/{ad}.csv"]), keep_default_na=False, dtype=str)
        for ad in ("egitim", "dogrulama")
    )
    testler = korunan()
    for ad, df, ayrilan in (("doğrulama/test", dogrulama, testler), ("eğitim/test", egitim, testler),
                            ("eğitim/doğrulama", egitim, [dogrulama])):
        sayi = int(cakisma(df, ayrilan).sum())
        if sayi:
            raise ValueError(f"{ad} arasında {sayi} satırda metin veya madde çakışması.")


def taban_verileri():
    d = oku(TABAN / "E5_deney.zip")
    ad = "e5_veri/egitim.csv"
    d[ad] = inceleme.uygula(d[ad], inceleme.oku(inceleme.KARARLAR.read_bytes()))
    d.update(ikinci.uygula(d, inceleme.oku(ikinci.KARARLAR.read_bytes())))
    d[ad] = son.uygula(d[ad], inceleme.oku(son.KARARLAR.read_bytes()))
    return d


def uret(hedef):
    if hedef.exists():
        raise FileExistsError(f"{hedef} zaten var. Üzerine yazılmaz; önce kendiniz taşıyın.")
    dosyalar = taban_verileri() | guncel_kurallar()
    veri_denetle(dosyalar)
    defter = json.loads(dosyalar["E5_deney.ipynb"])
    hucreler = ["".join(c["source"]) for c in defter["cells"]]
    hucreler[0] = hucreler[0].replace("3090 eğitim", "3081 eğitim")
    hucreler[4] = hucreler[4].replace("(3090,300,136)", "(3081,300,136)")
    if "3081 eğitim" not in hucreler[0] or "(3081,300,136)" not in hucreler[4]:
        raise ValueError("Defterdeki küme boyutları güncellenemedi.")
    eski_anahtar = re.search(r"Deney adayı ([0-9a-f]{12})", hucreler[0])[1]
    ozetler = {ad.split("/")[1]: ozet(b) for ad, b in dosyalar.items() if ad.startswith("e5_veri/")}
    anahtar = ozet((eski_anahtar + json.dumps(ozetler, sort_keys=True)).encode())[:12]
    hucreler[3], n = re.subn(r"(?m)^beklenen = \{.*\}$", lambda m: f"beklenen = {ozetler!r}", hucreler[3])
    if n != 1:
        raise ValueError("Defterde dosya özetleri bulunamadı")
    # Defterin kendi okunabilirlik hesabı yerine projedeki tek hesap
    hucreler[3], n = re.subn(r'for mod in \("sade_filtreler",', 'for mod in ("preprocessor","metrics","sade_filtreler",',
                             hucreler[3])
    hucreler[6], k = re.subn(r"def atesman\(text\):\n(?:    .*\n)+", "from sade_filtreler import atesman\n", hucreler[6])
    if n != 1 or k != 1:
        raise ValueError("Defterdeki okunabilirlik hesabı değiştirilemedi")
    for i, c in enumerate(hucreler):
        c = c.replace(eski_anahtar, anahtar).replace(ESKI_KLASOR, YENI_KLASOR)
        if i:
            compile("\n".join(s for s in c.splitlines() if not s.startswith(("!", "%"))), f"hücre {i+1}", "exec")
        hucreler[i] = c
        defter["cells"][i]["source"] = c.splitlines(True)
    if YENI_KLASOR not in hucreler[0] or YENI_KLASOR not in hucreler[3]:
        raise ValueError("Drive klasör adı yenilenemedi")
    dosyalar["E5_deney.ipynb"] = json.dumps(defter, ensure_ascii=False, indent=1).encode()
    dosyalar["BASLA.txt"] = hucreler[0].encode("utf-8-sig")
    dosyalar["manifest.json"] = json.dumps({k: ozet(v) for k, v in dosyalar.items() if k != "manifest.json"},
                                           indent=2).encode()
    hedef.mkdir(parents=True)
    with ZipFile(hedef / "E5_deney.zip", "w") as z:
        for ad, b in dosyalar.items():
            z.writestr(ZipInfo(ad), b, compress_type=ZIP_DEFLATED)
            if "/" not in ad:
                (hedef / ad).write_bytes(b)
    for ad in ("egitim.csv", "dogrulama.csv"):
        (hedef / ad).write_bytes(dosyalar[f"e5_veri/{ad}"])
    return anahtar


def eskimis(hedef):
    """Paketteki, güncel src/ sürümünden farklı kural dosyaları."""
    paket = oku(hedef / "E5_deney.zip")
    veri_denetle(paket)
    kurallar = guncel_kurallar()
    fark = [ad for ad, b in kurallar.items() if paket.get(ad) != b]
    for ad in ("E5_deney.ipynb", "BASLA.txt", "manifest.json"):
        if not (hedef / ad).is_file() or (hedef / ad).read_bytes() != paket.get(ad):
            fark.append(ad)
    for ad in ("egitim.csv", "dogrulama.csv"):
        if not (hedef / ad).is_file() or (hedef / ad).read_bytes() != paket[f"e5_veri/{ad}"]:
            fark.append(ad)
    taban = taban_verileri()
    fark.extend(sorted(set(paket) - set(taban) - set(kurallar)))
    for ad, b in taban.items():
        if ad.startswith("e5_veri/") and ad not in kurallar and paket.get(ad) != b:
            fark.append(ad)
    return fark


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--denetle", action="store_true")
    if p.parse_args().denetle:
        fark = eskimis(HEDEF)
        sys.exit(f"Paket eski, yeniden üretin: {', '.join(fark)}" if fark else 0)
    print("Deney adayı", uret(HEDEF), "->", HEDEF)
