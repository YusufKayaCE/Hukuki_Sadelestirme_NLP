"""
İnsan kararı bekleyen işleri iki Excel dostu CSV dosyasına toplar. Hiçbir eğitim ya da test dosyasını değiştirmez.

  python scripts/inceleme_listeleri.py            listeleri data/processed/inceleme_listeleri/ altında üretir
  python scripts/inceleme_listeleri.py --rapor    doldurulmuş tek hakem örneğinin hata oranını yazar

hukukcu_listesi.csv   : 17 altın çift, tartışmalı eğitim çiftleri, iki referans ve sözlük açıklamaları.
                        "karar" sütununa UYGUN, DÜZELT ya da ÇIKAR; gerekirse "duzeltme" sütununa doğru metin yazılır.
tek_hakem_ornek.csv   : yalnız yedek hakemin (G5) onayıyla eğitime giren çiftlerden rastgele 100 tanesi.
                        "hata" sütununa anlam değişmişse EVET, değişmemişse HAYIR yazılır.

Dosya varsa ve içeriği farklıysa (örneğin doldurulduysa) üzerine yazılmaz.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK), str(KOK / "scripts")]
from guvenli_yaz import csv_yaz  # noqa: E402
from kalite_denetimi import MAX_HATA_ORANI, _evet_hayir, wilson_araligi  # noqa: E402
from src.altin_ciftler import CIFTLER  # noqa: E402
from src.model import anlam_denetimi  # noqa: E402

P = KOK / "data" / "processed"
E5 = P / "e5_aday"
CIKTI = P / "inceleme_listeleri"
ORNEK, SEED = 100, 42

ALTIN_NOT = {
    0: "“açık veya örtülü olabilir” hükmü sonuç gibi yazılmış.",
    7: "Kaynakta olmayan “yazılı” şartı eklenmiş.",
    9: "Bütün ceza süreleri silinmiş.",
    10: "“ölümü ile birlikte yaralanması” yerine “ölümü veya yaralanması” yazılmış.",
    11: "Kaynakta olmayan “asılsız” eklenmiş, “somut fiil veya olgu” düşmüş.",
}
# denetim.csv "indeks" -> neden soruluyor (deney_v4 ve deney_v5 RAPOR.txt)
TARTISMALI = {
    "deney_v5": {51: "", 60: "", 61: "", 86: "", 147: "",
                 67: "“Şirketlerin tescil kayıtları” ifadesi “şirketlerin tescili” olmuş.",
                 190: "Ücret alacağına ayrılan kısım için “işçilerin payı” denmiş.",
                 211: "Yetki kuralı, dava açılabileceğini söyleyen ayrı bir cümleyle yazılmış."},
    "deney_v4": {i: "" for i in (10, 20, 115, 137, 172, 187, 191)},
}
SOZLUK_NOT = {
    "kamulaştırma": "“Devletleştirme” ayrı bir kavram.",
    "tereke": "Karşılık yalnız malları söylüyor, borçlar da terekeye dahil.",
    "rehin": "Karşılık yalnız taşınırı söylüyor, taşınmaz rehni de var.",
    "edinilmiş mallara katılma": "Borçlar düşülür ve artık değer paylaşılır; “eşit paylaşma” eksik görünüyor.",
    "kast": "“bililtizam” ile aynı karşılık veriliyor.",
    "bililtizam": "“kast” ile aynı karşılık veriliyor.",
    "hapis hakkı": "2026-12-22'de eklendi (TMK 950). Karşılığı doğrulayın.",
}


def _satir(oncelik, grup, kimlik, ozgun, sade, soru):
    return dict(oncelik=oncelik, grup=grup, kimlik=kimlik, ozgun=ozgun, sade=sade, soru=soru,
                karar="", duzeltme="", aciklama="")


def hukukcu_listesi() -> pd.DataFrame:
    r = []
    for i, (ozgun, sade, *_) in enumerate(CIFTLER):
        ret = anlam_denetimi(ozgun, sade)
        soru = ALTIN_NOT.get(i) or (f"Otomatik denetim: {ret}. " if ret else "") + "Anlam aynı mı?"
        r.append(_satir(1, "Altın test çifti", f"altin_{i + 1}", ozgun, sade, soru))
    for paket, satirlar in TARTISMALI.items():
        denetim = pd.read_csv(E5 / paket / "denetim.csv", keep_default_na=False, dtype=str).set_index("indeks")
        egitim = pd.read_csv(E5 / "deney_v5" / "egitim.csv", keep_default_na=False, dtype=str).set_index("id")
        for i, neden in satirlar.items():
            kimlik = denetim.loc[str(i), "id"]
            c = egitim.loc[kimlik]
            r.append(_satir(1, "Eğitim çifti", f"{kimlik} ({c.kanun} m. {c.madde})", c.original, c.simplified,
                            neden or "Otomatik karşılaştırma sınırda kaldı. Anlam aynı mı?"))
    d = pd.read_csv(E5 / "deney_v5" / "dogrulama.csv", keep_default_na=False).iloc[296]
    r.append(_satir(1, "Doğrulama çifti", "dogrulama 297", d.original, d.simplified,
                    "“Geçici işçi çalıştıran işveren” yalnız “işveren” olmuş, kapsam genişlemiş."))
    d = pd.read_csv(P / "test_modern_insan_v2.csv", keep_default_na=False).iloc[33]
    r.append(_satir(1, "İnsan testi v2", "satır 35", d.original, d.simplified, "“iki durumda” ifadesi eklenmiş."))
    # İlk insan formunu V9 sözlüğüyle geriye dönük değiştirme.
    kararlar = pd.read_csv(E5 / "inceleme_40/kararlar.csv", keep_default_na=False, dtype=str)
    ilk = kararlar[kararlar.tur == "Sözlük"].set_index("kimlik").form_hedef.to_dict()
    for t in json.loads((KOK / "data" / "legal_dictionary.json").read_text(encoding="utf-8"))["terms"]:
        soru = SOZLUK_NOT.get(t["term"])
        r.append(_satir(1 if soru else 2, "Sözlük", t["term"], t["term"], ilk.get(t["term"], f"{t['plain']} — {t['definition']}"),
                        soru or "Açıklama doğru ve yeterli mi?"))
    return pd.DataFrame(r).sort_values("oncelik", kind="stable")


def tek_hakem_ornegi() -> pd.DataFrame:
    z = pd.read_csv(P / "harici" / "harici_zincir.csv", keep_default_na=False, dtype=str)
    z = z[z["karar_kaynagi"].eq("G5") & z["kabul"].eq("True")]
    e = pd.read_csv(E5 / "deney_v5" / "egitim.csv", keep_default_na=False, dtype=str)
    e = e[e["original"].str.strip().isin(set(z["original"].str.strip()))]
    print(f"Yalnız G5 onaylı kabul: {len(z)}; bugünkü eğitim verisinde: {len(e)}")
    e = e.sample(min(ORNEK, len(e)), random_state=SEED)
    return e.assign(hata="", aciklama="")[["id", "kanun", "madde", "original", "simplified", "hata", "aciklama"]]


def rapor(yol, *, ornek=None) -> tuple:
    d = pd.read_csv(yol, encoding="utf-8-sig", sep=None, engine="python", keep_default_na=False, dtype=str)
    if d.empty or "hata" not in d:
        raise SystemExit("Boş örnek veya eksik hata sütunu.")
    if ornek is not None:
        alanlar = ["id", "kanun", "madde", "original", "simplified"]
        if not set(alanlar).issubset(d) or not d.id.is_unique or not (
            d[alanlar].set_index("id").sort_index().equals(ornek[alanlar].set_index("id").sort_index())
        ):
            raise SystemExit("Örnek eksik, yinelenmiş veya kaynak veri ile eşleşmiyor.")
    k = d["hata"].map(_evet_hayir)
    if k.eq("").any():
        raise SystemExit(f"{int(k.eq('').sum())} satırda `hata` EVET/HAYIR değil.")
    n = int(k.eq("evet").sum())
    alt, ust = wilson_araligi(n, len(k))
    print(f"Hata: {n}/{len(k)} (%{100 * n / len(k):.1f}; %95 aralık %{100 * alt:.1f}-%{100 * ust:.1f})")
    print("Sınır aşıldı: bu grup eğitimden ayrılmalı." if n / len(k) > MAX_HATA_ORANI else "Sınır (%5) aşılmadı.")
    if alt <= MAX_HATA_ORANI <= ust:
        print("Güven aralığı %5 eşiğini içeriyor. Grubun gerçek hata oranı eşik altında da üstünde de olabilir.")
    return n, len(k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rapor", action="store_true")
    if ap.parse_args().rapor:
        rapor(CIKTI / "tek_hakem_ornek.csv", ornek=tek_hakem_ornegi())
    else:
        for ad, df in (("hukukcu_listesi.csv", hukukcu_listesi()), ("tek_hakem_ornek.csv", tek_hakem_ornegi())):
            csv_yaz(df, CIKTI / ad, encoding="utf-8-sig")
            print(f"{CIKTI / ad}: {len(df)} satır")
