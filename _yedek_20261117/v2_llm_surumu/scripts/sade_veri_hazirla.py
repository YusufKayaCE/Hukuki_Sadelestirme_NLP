"""
Gerçek sadeleştirme (orijinal -> sade) veri setlerini hazırlar.

Çıktılar (data/processed/):
  - test_sade_altin.csv   : HİÇBİR ZAMAN eğitime girmeyen test kümesi.
                            60 elle yazılmış kanun cümlesi çifti + 17 altın standart çift.
  - sade_tohum_egitim.csv : 72 elle yazılmış eğitim çifti (LLM verisine ek, en kaliteli kısım).
  - test_haric_tutulacak.txt : Test kümesindeki orijinal cümleler (veri üretiminde atlanır).

Kaynak: data/gold/sade_ciftler_claude.tsv (idx -> data/raw/training_pairs.csv satır numarası).
Not: Bu sade metinler Claude tarafından yazılmıştır; hukukçu kontrolünden geçirilmesi önerilir.

Kullanım:  python scripts/sade_veri_hazirla.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RAW = os.path.join(ROOT, "data", "raw", "training_pairs.csv")
GOLD_TSV = os.path.join(ROOT, "data", "gold", "sade_ciftler_claude.tsv")
OUT_DIR = os.path.join(ROOT, "data", "processed")


def main() -> None:
    raw = pd.read_csv(RAW)
    gold = pd.read_csv(GOLD_TSV, sep="\t")
    if gold["idx"].duplicated().any():
        raise SystemExit("TSV içinde tekrar eden idx var.")

    rows = []
    for idx, split, simp in zip(gold["idx"], gold["split"], gold["simplified"]):
        r = raw.loc[idx]
        rows.append({
            "original": str(r["original"]).strip(),
            "simplified": str(simp).strip(),
            "source": f"Elle yazilmis ({r['source']})",
            "split": split,
        })
    df = pd.DataFrame(rows)

    altin = raw[raw["source"].astype(str).str.startswith("Altin")]
    altin_df = pd.DataFrame({
        "original": altin["original"].str.strip(),
        "simplified": altin["simplified"].str.strip(),
        "source": "Altin Standart (Dogrulanmis Kanun Cifti)",
        "split": "test",
    })

    test = pd.concat([df[df["split"] == "test"], altin_df], ignore_index=True).drop(columns="split")
    train = df[df["split"] == "train"].drop(columns="split").reset_index(drop=True)

    overlap = set(test["original"]) & set(train["original"])
    if overlap:
        raise SystemExit(f"Test ve eğitim kümeleri çakışıyor: {len(overlap)} cümle")

    os.makedirs(OUT_DIR, exist_ok=True)
    test.to_csv(os.path.join(OUT_DIR, "test_sade_altin.csv"), index=False)
    train.to_csv(os.path.join(OUT_DIR, "sade_tohum_egitim.csv"), index=False)
    with open(os.path.join(OUT_DIR, "test_haric_tutulacak.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(test["original"]))

    print(f"Test kümesi : {len(test)} çift -> data/processed/test_sade_altin.csv")
    print(f"Tohum eğitim: {len(train)} çift -> data/processed/sade_tohum_egitim.csv")


if __name__ == "__main__":
    main()
