"""Dış üretim (harici_v2, 3.450 çift) için hakem zincirini uygular (spec S38).

Zincir = kurallar (üretimde uygulandı) + Gemma liste hakemi + çerçeve hakemi.
Çerçeve kararı, çiftin hangi geçişlerde oylandığına göre:
  - G4 (GPT) oyladıysa: G2, G3, G4 üçü de varsa çoğunluk, yoksa G4.
  - G4 yoksa ve Gemini (G2/G3) oyladıysa: oylayan Gemini geçişlerinin hepsi EVET.
  - Yalnız G5 (Claude, yedek) oyladıysa: G5 (kullanıcı kararı 2026-12-13: G5-tek çiftler tutulur).
Oyu olmayan çift reddedilir.

Çıktı: data/processed/harici/harici_zincir.csv (tüm çiftler, karar sütunlarıyla; kabul = zincirden geçti).
"""
import argparse
from pathlib import Path

import pandas as pd

from guvenli_yaz import YARDIM, csv_yaz

KOK = Path(__file__).resolve().parent.parent
GECISLER = (2, 3, 4, 5)


def yollar(kok=KOK):
    h = Path(kok) / "data" / "processed" / "harici"
    return dict(harici=h / "harici_v2.csv", liste=h / "harici_hakem.csv", cikti=h / "harici_zincir.csv",
                oylar={g: h / f"harici_gemini_v2_gecis{g}.csv" for g in GECISLER})


def cerceve_karari(oy):
    """oy: {geçiş: True/False (EVET mi)}. Dönüş: (karar ya da None, karar kaynağı)."""
    if 4 in oy:
        if all(g in oy for g in (2, 3)):
            return sum(oy[g] for g in (2, 3, 4)) >= 2, "cogunluk(G2,G3,G4)"
        return oy[4], "G4"
    gemini = [g for g in (2, 3) if g in oy]
    if gemini:
        return all(oy[g] for g in gemini), "&".join(f"G{g}" for g in gemini)
    if 5 in oy:
        return oy[5], "G5"
    return None, "oysuz"


def zincir(y):
    h = pd.read_csv(y["harici"], keep_default_na=False)
    h.insert(0, "id", [f"h{i:05d}" for i in range(len(h))])
    liste = pd.read_csv(y["liste"], keep_default_na=False)
    assert len(liste) == len(h) and (liste["original"].values == h["original"].values).all() \
        and (liste["simplified"].values == h["simplified"].values).all(), "harici_hakem.csv harici_v2 ile hizalı değil"
    h["liste"] = liste["liste"].astype(str).eq("True").values
    oylar = {}
    for g, f in y["oylar"].items():
        if not f.exists():
            continue
        d = pd.read_csv(f, keep_default_na=False, dtype=str)
        d = d[d["kume"] == "harici"]
        assert not d["id"].duplicated().any(), f"{f.name}: yinelenen kimlik"
        assert d["karar"].isin(["EVET", "HAYIR"]).all(), f"{f.name}: geçersiz karar"
        oylar[g] = d.set_index("id")["karar"].eq("EVET")
    kararlar = [cerceve_karari({g: bool(o[i]) for g, o in oylar.items() if i in o.index}) for i in h["id"]]
    h["cerceve"] = [k for k, _ in kararlar]
    h["karar_kaynagi"] = [s for _, s in kararlar]
    h["kabul"] = h["liste"] & h["cerceve"].eq(True)
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--yenile", action="store_true", help=YARDIM)
    args = ap.parse_args()
    y = yollar()
    h = zincir(y)
    yeni = csv_yaz(h, y["cikti"], args.yenile)
    print(f"{'Yazıldı' if yeni else 'Değişiklik yok'}: {y['cikti'].relative_to(KOK)}  ({len(h)} çift)")
    t = h.groupby("karar_kaynagi").agg(cift=("id", "size"), cerceve_evet=("cerceve", lambda s: int(s.eq(True).sum())),
                                       kabul=("kabul", "sum"))
    print(t.to_string())
    print(f"Liste hakemi reddi: {int((~h['liste']).sum())}; zincirden geçen toplam: {int(h['kabul'].sum())}/{len(h)}")


if __name__ == "__main__":
    main()
