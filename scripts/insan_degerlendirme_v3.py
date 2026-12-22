"""
Bağımsız insan değerlendirmesi v3 (spec S39). Geliştirmede hiç görülmemiş maddelerden kaynak seçer, modelleri uygulama
akışıyla (HybridSimplifier + anlam koruma) çalıştırır, kör değerlendirme formu üretir ve puanlar.

  python scripts/insan_degerlendirme_v3.py sec                      # test_modern_kaynak_v3.csv (bir kez)
  python scripts/insan_degerlendirme_v3.py uret E3 hukuki_model_e3  # insan_v3_cikti_E3.csv (Windows, CPU olur)
  python scripts/insan_degerlendirme_v3.py form A B                 # degerlendirme_v3/form_A.csv, form_B.csv, anahtar.csv
  python scripts/insan_degerlendirme_v3.py puanla                   # degerlendirme_v3/rapor.md

Ölçütler (her satır kaynak + aday; sistem adı gizli, sıra karışık):
  anlam   2 tam korunmuş | 1 küçük kayıp/belirsizlik | 0 anlam değişmiş ya da hukuki hata
  sadelik 1 kaynaktan zor | 2 aynı | 3 biraz sade | 4 belirgin sade | 5 çok sade
  dil     1 bozuk | 2 küçük hata | 3 doğal
Testler: tests/test_insan_degerlendirme_v3.py
"""
import argparse
import glob
import re
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
P = os.path.join(ROOT, "data", "processed")
D = os.path.join(P, "degerlendirme_v3")
KAYNAK = os.path.join(P, "test_modern_kaynak_v3.csv")
OLCUTLER = {"anlam": (0, 2), "sadelik": (1, 5), "dil": (1, 3)}
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


def sec(toplam: int = 100, seed: int = 2027) -> pd.DataFrame:
    """v2 kuralı + v2 kaynak maddeleri ve v2 cümleleri de dışlanır."""
    import insan_test_v2 as v2
    from modern_cumle_havuzu import JSONL, KANUNLAR, aday_cumleler, benzerlik_anahtari, test_kaynaklarini_sec
    if os.path.exists(KAYNAK):
        raise SystemExit(f"{KAYNAK} zaten var; yeniden seçilmez.")
    metin = {}
    for s in open(JSONL, encoding="utf-8"):
        r = json.loads(s)
        if str(r.get("law_number")).isdigit() and int(r["law_number"]) in KANUNLAR:
            metin[int(r["law_number"])] = r["text"]
    k2 = pd.read_csv(os.path.join(P, "test_modern_kaynak_v2.csv"))
    haric = v2.haric_maddeler() | set(zip(k2["kanun"], k2["madde"]))
    t = pd.read_csv(os.path.join(P, "test_gercek.csv"), keep_default_na=False)
    altin = [benzerlik_anahtari(x) for x in t.loc[t["test_turu"] == "altin_modern", "original"].astype(str)]
    df = aday_cumleler(metin, haric, altin, 10, 70)
    gorulen = v2.gorulen_cumleler() | set(pd.read_csv(os.path.join(P, "test_modern_insan_v2.csv"))["original"].str.strip())
    df = df[~df["original"].str.strip().isin(gorulen)]
    pay = v2.paylar(df.groupby("kanun")["madde"].nunique().to_dict(), toplam)
    out = pd.concat([test_kaynaklarini_sec(df[df["kanun"] == k], p, seed + k) for k, p in pay.items() if p],
                    ignore_index=True)
    assert not set(zip(out["kanun"], out["madde"])) & haric
    out.to_csv(KAYNAK, index=False)
    print(f"{len(out)} kaynak -> {KAYNAK}\n{pd.crosstab(out['kanun'], out['zorluk'])}")
    return out


def uret(ad: str, model_yolu: str) -> None:
    from scripts.guvenli_yaz import csv_yaz
    from src.model import HybridSimplifier
    hs = HybridSimplifier(model_name_or_path=model_yolu, device="cpu")
    if not hs.simplifier.is_loaded:
        raise SystemExit(f"Model yüklenemedi: {model_yolu}")
    k = pd.read_csv(KAYNAK)
    satirlar = []
    for i, x in enumerate(k["original"], 1):
        r = hs.simplify(x)
        dt = r["sentence_details"]
        satirlar.append({"original": x, "output": r["simplified_text"],
                         "model_output": " ".join(d.get("model_output", "") for d in dt),
                         "status": ";".join(d.get("status", "") for d in dt)})
        print(f"\r{i}/{len(k)}", end="", flush=True)
    yol = os.path.join(P, f"insan_v3_cikti_{ad}.csv")
    csv_yaz(pd.DataFrame(satirlar), yol, yenile=True)  # önceki çıktı tarihli kopyada kalır
    print(f"\n-> {yol}")


def form(degerlendiriciler: list, seed: int = 7) -> pd.DataFrame:
    """Aynı (kaynak, aday) bir kez sorulur; anahtar hangi sistemlere ait olduğunu tutar."""
    os.makedirs(D, exist_ok=True)
    anahtar_yolu = os.path.join(D, "anahtar.csv")
    if os.path.exists(anahtar_yolu) or glob.glob(os.path.join(D, "form_*.csv")):
        raise SystemExit("Form zaten üretildi; anahtar değiştirilmez.")
    if not degerlendiriciler or len({d.casefold() for d in degerlendiriciler}) != len(degerlendiriciler):
        raise SystemExit("Değerlendirici adları boş veya yinelenmiş.")
    dosyalar = [f for f in sorted(glob.glob(os.path.join(P, "insan_v3_cikti_*.csv")))
                if not re.search(r"_yedek_\d{8}_\d{6}(?:_\d+)?\.csv$", f)]
    if not dosyalar:
        raise SystemExit("Önce 'uret' çalıştırılmalı.")
    yol = os.path.join(P, os.path.basename(KAYNAK))
    kaynaklar = None
    if os.path.exists(yol):
        kaynak = pd.read_csv(yol, keep_default_na=False, dtype=str).original
        if not kaynak.is_unique or kaynak.str.strip().eq("").any():
            raise SystemExit("Kaynak dosyasında boş veya yinelenen cümle var.")
        kaynaklar = set(kaynak)
    modeller = []
    for f in dosyalar:
        x = pd.read_csv(f, keep_default_na=False, dtype=str)
        if kaynaklar is None:
            kaynaklar = set(x.original)
        if x.empty or not x.original.is_unique or set(x.original) != kaynaklar or x.output.str.strip().eq("").any():
            raise SystemExit(f"{os.path.basename(f)}: eksik, yinelenen veya eşleşmeyen model çıktısı.")
        modeller.append(x.assign(sistem=os.path.basename(f)[15:-4]))
    c = pd.concat(modeller)
    a = (c.groupby(["original", "output"], sort=False)["sistem"].agg(lambda s: "|".join(sorted(s))).reset_index()
         .sample(frac=1, random_state=seed).reset_index(drop=True))
    a.insert(0, "no", range(1, len(a) + 1))
    a.to_csv(anahtar_yolu, index=False)
    f = a.rename(columns={"original": "kaynak", "output": "aday"})[["no", "kaynak", "aday"]].assign(
        **{k: "" for k in OLCUTLER}, notlar="")
    for d in degerlendiriciler:
        f.to_csv(os.path.join(D, f"form_{d}.csv"), index=False, encoding="utf-8-sig")
    print(f"{len(f)} satır; formlar: {', '.join(degerlendiriciler)} -> {D}")
    return a


def kappa(a, b, k_min: int, k_max: int) -> float:
    """Karesel ağırlıklı Cohen kappa."""
    k = np.arange(k_min, k_max + 1)
    o = pd.crosstab(pd.Categorical(a, k), pd.Categorical(b, k), dropna=False).to_numpy(float)
    w = (np.subtract.outer(k, k) ** 2) / (k_max - k_min) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    return float(1 - (w * o).sum() / (w * e).sum()) if (w * e).sum() else float("nan")


def wilson(x: int, n: int, z: float = 1.96):
    if not n:
        return (float("nan"),) * 2
    p, m = x / n, z * np.sqrt(x / n * (1 - x / n) / n + z * z / (4 * n * n))
    return ((p + z * z / (2 * n) - m) / (1 + z * z / n), (p + z * z / (2 * n) + m) / (1 + z * z / n))


def oku_formlar() -> pd.DataFrame:
    anahtar = pd.read_csv(os.path.join(D, "anahtar.csv"), keep_default_na=False, dtype=str)
    if anahtar.empty or not anahtar.no.is_unique or not anahtar.no.str.fullmatch("[1-9][0-9]*").all():
        raise SystemExit("Anahtar boş veya numaraları hatalı.")
    beklenen = anahtar.rename(columns={"original": "kaynak", "output": "aday"}).set_index("no")[["kaynak", "aday"]]
    parcalar = []
    for f in sorted(glob.glob(os.path.join(D, "form_*.csv"))):
        if re.search(r"_yedek_\d{8}_\d{6}(?:_\d+)?\.csv$", f):
            continue
        x = pd.read_csv(f, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        if not {"no", "kaynak", "aday", *OLCUTLER}.issubset(x.columns):
            raise SystemExit(f"{os.path.basename(f)}: form sütunları eksik.")
        if not x.no.is_unique or set(x.no) != set(beklenen.index):
            raise SystemExit(f"{os.path.basename(f)}: eksik, yabancı veya yinelenmiş numara.")
        satirlar = x.set_index("no").loc[beklenen.index, ["kaynak", "aday"]]
        if not satirlar.equals(beklenen):
            raise SystemExit(f"{os.path.basename(f)}: kaynak veya aday anahtarla eşleşmiyor.")
        x["no"] = x.no.astype(int)
        for o, (lo, hi) in OLCUTLER.items():
            v = pd.to_numeric(x[o], errors="coerce")
            hata = x.loc[~v.between(lo, hi) | (v % 1 != 0), "no"].tolist()
            if hata:
                raise SystemExit(f"{os.path.basename(f)}: '{o}' boş/geçersiz satırlar: {hata[:20]}")
            x[o] = v.astype(int)
        parcalar.append(x.assign(degerlendirici=os.path.basename(f)[5:-4]))
    if not parcalar:
        raise SystemExit("Doldurulmuş form yok.")
    return pd.concat(parcalar, ignore_index=True)


def puanla() -> str:
    f = oku_formlar()
    a = pd.read_csv(os.path.join(D, "anahtar.csv"), keep_default_na=False)
    r = f.merge(a[["no", "sistem"]], on="no").assign(sistem=lambda d: d["sistem"].str.split("|")).explode("sistem")
    sat = ["# İnsan değerlendirmesi v3 – sonuç", "", f"Değerlendirici: {', '.join(f['degerlendirici'].unique())}", ""]
    sat += ["| Sistem | n | anlam ort | anlam=0 % (GA) | sadelik ort | sadelik≥3 % | dil ort |", "|---|---|---|---|---|---|---|"]
    for s, g in r.groupby("sistem"):
        m = g.groupby("no")[list(OLCUTLER)].agg(["mean", "min"])  # madde: değerlendirici ortalaması; anlam=0 herhangi biri
        n, x = len(m), int((m[("anlam", "min")] == 0).sum())
        lo, hi = wilson(x, n)
        sat.append(f"| {s} | {n} | {m[('anlam', 'mean')].mean():.2f} | {100 * x / n:.1f} ({100 * lo:.1f}–{100 * hi:.1f}) | "
                   f"{m[('sadelik', 'mean')].mean():.2f} | {100 * (m[('sadelik', 'mean')] >= 3).mean():.1f} | "
                   f"{m[('dil', 'mean')].mean():.2f} |")
    d = f["degerlendirici"].unique()
    if len(d) >= 2:
        sat += ["", "Uyum (karesel ağırlıklı kappa):"]
        x, y = (f[f["degerlendirici"] == k].set_index("no").sort_index() for k in d[:2])
        sat += [f"- {o}: {kappa(x[o], y[o], lo, hi):.2f}" for o, (lo, hi) in OLCUTLER.items()]
    metin = "\n".join(sat) + "\n"
    open(os.path.join(D, "rapor.md"), "w", encoding="utf-8").write(metin)
    print(metin)
    return metin


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", choices=["sec", "uret", "form", "puanla"])
    ap.add_argument("arg", nargs="*")
    ap.add_argument("--toplam", type=int, default=100)
    g = ap.parse_args()
    if g.komut == "sec":
        sec(g.toplam)
    elif g.komut == "uret":
        uret(*g.arg)
    elif g.komut == "form":
        form(g.arg or ["A", "B"])
    else:
        puanla()
