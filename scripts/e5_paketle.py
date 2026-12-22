"""Güncel koruma kurallarıyla Colab E5 eğitim paketini üretir. Veri değişmez, eğitim başlatmaz, ağa bağlanmaz.

  python -X utf8 scripts/e5_paketle.py             data/processed/e5_aday/deney_v6 klasörünü oluşturur
  python -X utf8 scripts/e5_paketle.py --denetle   var olan paketteki kurallar güncel src/ ile aynı mı?

Eğitim, doğrulama verisi ve defter deney_v5 paketinden aynen alınır. Yalnız kural dosyaları, dosya özetleri ve Drive
klasör adı yenilenir; böylece eski Drive klasöründeki kontrol noktalarıyla karışmaz.
"""
import argparse
import json
import re
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

KOK = Path(__file__).resolve().parents[1]
E5 = KOK / "data/processed/e5_aday"
TABAN, HEDEF = E5 / "deney_v5", E5 / "deney_v6"
ESKI_KLASOR, YENI_KLASOR = "e5_deney_v8", "e5_deney_v9"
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
    for ad, beklenen in json.loads(dosyalar["manifest.json"]).items():
        if ozet(dosyalar[ad]) != beklenen:
            raise ValueError(f"{zip_yolu.name} içindeki {ad} bozuk")
    return dosyalar


def guncel_kurallar():
    return {f"e5_veri/{ad}": (KOK / "src" / kaynak).read_bytes() for ad, kaynak in KURALLAR.items()}


def uret(hedef):
    if hedef.exists():
        raise FileExistsError(f"{hedef} zaten var. Üzerine yazılmaz; önce kendiniz taşıyın.")
    dosyalar = oku(TABAN / "E5_deney.zip") | guncel_kurallar()
    defter = json.loads(dosyalar["E5_deney.ipynb"])
    hucreler = ["".join(c["source"]) for c in defter["cells"]]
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
    return anahtar


def eskimis(hedef):
    """Paketteki, güncel src/ sürümünden farklı kural dosyaları."""
    paket = oku(hedef / "E5_deney.zip")
    return [ad for ad, b in guncel_kurallar().items() if paket.get(ad) != b]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--denetle", action="store_true")
    if p.parse_args().denetle:
        fark = eskimis(HEDEF)
        sys.exit(f"Paket eski, yeniden üretin: {', '.join(fark)}" if fark else 0)
    print("Deney adayı", uret(HEDEF), "->", HEDEF)
