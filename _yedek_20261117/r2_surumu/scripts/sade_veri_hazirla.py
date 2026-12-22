"""
İnternetten çekilen GERÇEK verilerden eğitim / doğrulama / test kümelerini hazırlar.
Hiçbir hedef metin LLM ya da kural ile üretilmez.

Girdiler:
  - data/processed/kanun_paralel_ciftler.csv  (scripts/kanun_paralel_veri_indir.py)
        eski kanun cümlesi -> yeni, dili sadeleştirilmiş kanun cümlesi
  - data/raw/training_pairs.csv içindeki 17 "Altin Standart" çift (projenin kendi verisi)

Bölme, MADDE düzeyinde yapılır: aynı eski maddeden gelen cümleler hep aynı kümeye düşer,
böylece test cümlesinin "kardeşi" eğitimde görülmez.

Çıktılar (data/processed/):
  - egitim_gercek.csv     : eğitim
  - dogrulama_gercek.csv  : model seçimi (SARI) için
  - test_gercek.csv       : HİÇ eğitime girmez. 'test_turu' sütunu:
        "eski_yeni_kanun" -> kanun çiftlerinden ayrılan maddeler
        "altin_modern"    -> 17 altın çift (bugünkü kanun dili -> sade; uygulamanın asıl işi)
  - test_haric_tutulacak.txt : test kümesindeki kaynak cümleler

Kullanım:  python scripts/sade_veri_hazirla.py [--test-orani 0.1 --dogrulama-orani 0.08]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PARALEL = os.path.join(ROOT, "data", "processed", "kanun_paralel_ciftler.csv")
RAW = os.path.join(ROOT, "data", "raw", "training_pairs.csv")
OUT_DIR = os.path.join(ROOT, "data", "processed")
KOLONLAR = ["original", "simplified", "source"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-orani", type=float, default=0.10)
    ap.add_argument("--dogrulama-orani", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kanun-ust-siniri", type=int, default=900,
                    help="Eğitimde tek bir kanun çiftinden en fazla bu kadar çift (6762->6102 verinin çoğunu "
                         "oluşturduğu için model ticaret/deniz hukukuna kaymasın). 0 = sınırsız")
    args = ap.parse_args()

    if not os.path.exists(PARALEL):
        raise SystemExit(f"{PARALEL} yok. Önce: python scripts/kanun_paralel_veri_indir.py")
    df = pd.read_csv(PARALEL).dropna(subset=["original", "simplified"])
    df["original"] = df["original"].str.strip()
    df["simplified"] = df["simplified"].str.strip()

    raw = pd.read_csv(RAW)
    altin = raw[raw["source"].astype(str).str.startswith("Altin")]
    altin = pd.DataFrame({
        "original": altin["original"].str.strip(),
        "simplified": altin["simplified"].str.strip(),
        "source": "Altin Standart (Dogrulanmis Kanun Cifti)",
        "test_turu": "altin_modern",
    })

    # Madde düzeyinde, her kanun çifti içinde ayrı ayrı bölme
    rng = np.random.default_rng(args.seed)
    df["grup"] = df["kanun_cifti"].astype(str) + ":" + df["eski_madde"].astype(str)
    kume = {}
    for _, g in df.groupby("kanun_cifti"):
        gruplar = list(g["grup"].unique())
        rng.shuffle(gruplar)
        n_test = max(1, int(round(len(gruplar) * args.test_orani)))
        n_val = max(1, int(round(len(gruplar) * args.dogrulama_orani)))
        for i, gr in enumerate(gruplar):
            kume[gr] = "test" if i < n_test else ("dogrulama" if i < n_test + n_val else "egitim")
    df["kume"] = df["grup"].map(kume)

    test = pd.concat([df[df["kume"] == "test"].assign(test_turu="eski_yeni_kanun")[KOLONLAR + ["test_turu"]], altin],
                     ignore_index=True)
    test_kaynak = set(test["original"])
    egitim = df[(df["kume"] == "egitim") & ~df["original"].isin(test_kaynak)]
    if args.kanun_ust_siniri:
        # Sınırı aşan kanunda, eski terimi en çok azalan (en çok sadeleşen) çiftler tutulur
        egitim = egitim.assign(_kazanc=egitim.get("arkaik_kaynak", 0) - egitim.get("arkaik_hedef", 0))
        egitim = (egitim.sort_values(["_kazanc", "benzerlik"], ascending=False)
                  .groupby("kanun_cifti", group_keys=False).head(args.kanun_ust_siniri)
                  .sample(frac=1.0, random_state=args.seed))
    print("Eğitimde kanun dağılımı:\n" + egitim["kanun_cifti"].value_counts().to_string())
    egitim = egitim[KOLONLAR]
    dogrulama = df[(df["kume"] == "dogrulama") & ~df["original"].isin(test_kaynak)][KOLONLAR]

    if set(egitim["original"]) & test_kaynak:
        raise SystemExit("Test ve eğitim kümeleri çakışıyor!")

    os.makedirs(OUT_DIR, exist_ok=True)
    egitim.to_csv(os.path.join(OUT_DIR, "egitim_gercek.csv"), index=False)
    dogrulama.to_csv(os.path.join(OUT_DIR, "dogrulama_gercek.csv"), index=False)
    test.to_csv(os.path.join(OUT_DIR, "test_gercek.csv"), index=False)
    with open(os.path.join(OUT_DIR, "test_haric_tutulacak.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(test["original"]))

    print(f"Eğitim    : {len(egitim)} çift -> data/processed/egitim_gercek.csv")
    print(f"Doğrulama : {len(dogrulama)} çift -> data/processed/dogrulama_gercek.csv")
    print(f"Test      : {len(test)} çift -> data/processed/test_gercek.csv")
    print(test["test_turu"].value_counts().to_string())


if __name__ == "__main__":
    main()
