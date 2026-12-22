"""
İnternetten çekilen GERÇEK verilerden eğitim / doğrulama / test kümelerini hazırlar.
Hiçbir hedef metin LLM ya da kural ile üretilmez.

Girdiler:
  - data/processed/kanun_paralel_ciftler.csv  (scripts/kanun_paralel_veri_indir.py)
        eski kanun cümlesi -> yeni, dili sadeleştirilmiş kanun cümlesi
  - data/raw/training_pairs.csv içindeki 17 "Altin Standart" çift (projenin kendi verisi)

Bölme, MADDE düzeyinde yapılır: aynı eski maddeden gelen cümleler hep aynı kümeye düşer.
Yedi korunan kümedeki metinler ve yeni kanun maddeleri eğitim ve doğrulamadan da çıkarılır.

Çıktılar (data/processed/):
  - egitim_gercek.csv     : eğitim
  - dogrulama_gercek.csv  : model seçimi (SARI) için
  - test_gercek.csv       : HİÇ eğitime girmez. 'test_turu' sütunu:
        "eski_yeni_kanun" -> kanun çiftlerinden ayrılan maddeler
        "altin_modern"    -> 17 altın çift (bugünkü kanun dili -> sade; uygulamanın asıl işi)
  - test_haric_tutulacak.txt : test kümesindeki kaynak cümleler

3. tur filtreleri (yalnızca eğitim ve doğrulamaya uygulanır; test sabit kalır ki turlar kıyaslanabilsin):
  - Sayı uyuşmazlığı: kaynak ve hedefteki sayılar (rakam ya da "beş", "on" gibi sözcük) farklıysa çift atılır.
    Yeni kanunlar cezaları, süreleri ve madde atıflarını değiştirdi; model bunları "sadeleştirme" sanıp
    sayı uyduruyor ya da ceza kısmını düşürüyordu.
  - İçerik değişikliği: hedefte kaynağın içerik sözcüklerinin çok azı kalmışsa (yeniden yazılmış madde) atılır.
  - Neredeyse kopya: hedefin %85'inden fazlası kaynaktan aynen geliyorsa atılır (modele kopyalamayı öğretiyor).
  - Ağırlıklandırma: --agirlik-tekrar > 1 verilirse çok sadeleşen çiftler (eski terim azalması ≥ 2 ya da kopya
    oranı < %55) eğitimde o kadar kez yer alır. Varsayılan 1: tekrar yok (spec S12).
  - Test: data/processed/test_gercek.csv varsa aynen korunur (--testi-yenile ile yeniden bölünür).

Modern→sade deneyi (spec .scratch/modern-sadelestirme-deneyi/spec.md, adım 6):
  - Sayı, kopya ve içerik ölçüleri ortak src/sade_filtreler.py'den gelir (sentetik veriyle aynı tanımlar;
    kopya oranında madde/fıkra/bent atıfları sayılmaz).
  - Kanun çifti başına üst sınır 300 (S4). Yalnızca 6762->6102 TTK bu sınırı aşar.
  - Eğitim ve doğrulama satırlarına kaynak_turu = "eski_yeni" yazılır (S8: val_eski_yeni ayrımı).
  - Yeni teste iki bayrak eklenir (S7). Sabit testin bayrakları değiştirilmez.
        sayi_degismis   : kaynak ve hedefteki sayılar farklı
        eski_yeni_temiz : eski_yeni_kanun satırı ve sayısı değişmemiş. "tam" rapor tüm eski_yeni_kanun
                          satırlarını, "temiz" rapor yalnızca eski_yeni_temiz satırlarını kullanır.

Kullanım:  python scripts/sade_veri_hazirla.py [--test-orani 0.1 --dogrulama-orani 0.08]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from korunan_testler import cakisma, korunan  # noqa: E402
from guvenli_yaz import YARDIM, csv_yaz, yaz  # noqa: E402
from sade_filtreler import icerik_korunumu, kopya_orani, sayilar  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PARALEL = os.path.join(ROOT, "data", "processed", "kanun_paralel_ciftler.csv")
RAW = os.path.join(ROOT, "data", "raw", "training_pairs.csv")
OUT_DIR = os.path.join(ROOT, "data", "processed")
KOLONLAR = ["original", "simplified", "source"]

KAYNAK_TURU = "eski_yeni"


def sayi_bayraklari(test: pd.DataFrame) -> pd.DataFrame:
    """Teste tam/temiz rapor bayraklarını ekler (spec S7); satırlara ve mevcut sütunlara dokunmaz."""
    degismis = [sayilar(a) != sayilar(b) for a, b in zip(test["original"], test["simplified"])]
    t = test.assign(sayi_degismis=degismis)
    return t.assign(eski_yeni_temiz=(t["test_turu"] == "eski_yeni_kanun") & ~t["sayi_degismis"])


def filtrele(df: pd.DataFrame, ad: str, max_kopya: float, min_icerik: float) -> pd.DataFrame:
    df = df.assign(_kopya=[kopya_orani(a, b) for a, b in zip(df["original"], df["simplified"])],
                   _icerik=[icerik_korunumu(a, b) for a, b in zip(df["original"], df["simplified"])],
                   _sayi=[sayilar(a) != sayilar(b) for a, b in zip(df["original"], df["simplified"])])
    neden = pd.Series("", index=df.index)
    neden[df["_sayi"]] = "sayi_uyusmazligi"
    neden[(neden == "") & (df["_icerik"] < min_icerik)] = "icerik_degisikligi"
    neden[(neden == "") & (df["_kopya"] > max_kopya)] = "neredeyse_kopya"
    print(f"\n{ad}: {len(df)} çift, atılan:")
    print(pd.crosstab(df["kanun_cifti"], neden.replace("", "kaldi")).to_string())
    return df[neden == ""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-orani", type=float, default=0.10)
    ap.add_argument("--dogrulama-orani", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kanun-ust-siniri", type=int, default=300,
                    help="Eğitimde tek bir kanun çiftinden en fazla bu kadar çift (6762->6102 verinin çoğunu "
                         "oluşturduğu için model ticaret/deniz hukukuna kaymasın; spec S4). 0 = sınırsız")
    ap.add_argument("--max-kopya", type=float, default=0.85,
                    help="Hedefin bu orandan fazlası kaynaktan aynen geliyorsa çift atılır")
    ap.add_argument("--min-icerik", type=float, default=0.25,
                    help="Kaynağın içerik sözcüklerinin bu orandan azı hedefte kalmışsa (yeniden yazım) atılır")
    ap.add_argument("--agirlik-tekrar", type=int, default=1,
                    help="Çok sadeleşen çiftler eğitimde kaç kez yer alsın (1 = ağırlıklandırma yok)")
    ap.add_argument("--testi-yenile", action="store_true",
                    help="Var olan test_gercek.csv'yi korumak yerine testi yeniden böl")
    ap.add_argument("--egitim-cikti", default=None,
                    help="Verilirse yalnız eğitim kümesi bu dosyaya yazılır; egitim_gercek/dogrulama_gercek/"
                         "test_gercek dosyalarına dokunulmaz (ör. E4 için ayrı veri sürümü)")
    ap.add_argument("--yenile", action="store_true", help=YARDIM)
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

    eski_test_yolu = os.path.join(OUT_DIR, "test_gercek.csv")
    testi_koru = os.path.exists(eski_test_yolu) and not args.testi_yenile
    if testi_koru:
        # Turlar arası adil kıyas için test sabit: önceki testteki maddeler testte kalır, başka madde test olmaz
        eski_test = pd.read_csv(eski_test_yolu)
        test = eski_test
        test_gruplari = set(df.loc[df["original"].isin(set(eski_test["original"])), "grup"])
        df.loc[df["grup"].isin(test_gruplari), "kume"] = "test"
        df.loc[(df["kume"] == "test") & ~df["grup"].isin(test_gruplari), "kume"] = "egitim"
        print(f"Var olan test kümesi korundu: {len(test)} çift ({eski_test_yolu})")
    else:
        test = pd.concat([df[df["kume"] == "test"].assign(test_turu="eski_yeni_kanun")[KOLONLAR + ["test_turu"]],
                          altin], ignore_index=True)
    # Eski madde tek başına yeterli değil. Birden çok madde aynı yeni hükme hizalanabilir.
    yasak = korunan(OUT_DIR, gercek=test)
    if args.testi_yenile and os.path.exists(eski_test_yolu):
        yasak.append(pd.read_csv(eski_test_yolu, keep_default_na=False))
    df = df.loc[~cakisma(df, yasak)].copy()
    ayrilan = [df[df.kume == "dogrulama"]]
    dogrulama_yolu = os.path.join(OUT_DIR, "dogrulama_gercek.csv")
    if args.egitim_cikti and os.path.exists(dogrulama_yolu):
        ayrilan.append(pd.read_csv(dogrulama_yolu, keep_default_na=False))
    df = df.loc[~(df.kume.eq("egitim") & cakisma(df, ayrilan))]
    test_kaynak = set(test["original"])
    egitim = filtrele(df[(df["kume"] == "egitim") & ~df["original"].isin(test_kaynak)], "Eğitim",
                      args.max_kopya, args.min_icerik)
    if args.kanun_ust_siniri:
        # Sınırı aşan kanunda, eski terimi en çok azalan (en çok sadeleşen) çiftler tutulur
        egitim = egitim.assign(_kazanc=egitim.get("arkaik_kaynak", 0) - egitim.get("arkaik_hedef", 0))
        egitim = (egitim.sort_values(["_kazanc", "benzerlik"], ascending=False)
                  .groupby("kanun_cifti", group_keys=False).head(args.kanun_ust_siniri)
                  .sample(frac=1.0, random_state=args.seed))
    if args.agirlik_tekrar > 1:
        kazanc = egitim.get("arkaik_kaynak", 0) - egitim.get("arkaik_hedef", 0)
        cok_sade = egitim[(kazanc >= 2) | (egitim["_kopya"] < 0.55)]
        egitim = pd.concat([egitim] + [cok_sade] * (args.agirlik_tekrar - 1)).sample(frac=1.0, random_state=args.seed)
        print(f"\nÇok sadeleşen {len(cok_sade)} çift eğitimde {args.agirlik_tekrar} kez yer alıyor.")
    print("\nEğitimde kanun dağılımı:\n" + egitim["kanun_cifti"].value_counts().to_string())
    print(f"Eğitimde ortalama kopya oranı: %{egitim['_kopya'].mean() * 100:.1f}")
    egitim = egitim[KOLONLAR].assign(kaynak_turu=KAYNAK_TURU)
    dogrulama = filtrele(df[(df["kume"] == "dogrulama") & ~df["original"].isin(test_kaynak)], "Doğrulama",
                         args.max_kopya, args.min_icerik)[KOLONLAR].assign(kaynak_turu=KAYNAK_TURU)
    if not testi_koru:
        test = sayi_bayraklari(test)

    if set(egitim["original"]) & test_kaynak:
        raise SystemExit("Test ve eğitim kümeleri çakışıyor!")

    if args.egitim_cikti:
        if os.path.exists(args.egitim_cikti):
            raise SystemExit(f"{args.egitim_cikti} zaten var; üzerine yazılmaz.")
        egitim.to_csv(args.egitim_cikti, index=False)
        print(f"Eğitim    : {len(egitim)} çift -> {args.egitim_cikti} (diğer dosyalara dokunulmadı)")
        return

    csv_yaz(egitim, os.path.join(OUT_DIR, "egitim_gercek.csv"), args.yenile)
    csv_yaz(dogrulama, os.path.join(OUT_DIR, "dogrulama_gercek.csv"), args.yenile)
    if not testi_koru:
        csv_yaz(test, eski_test_yolu, args.yenile)
    yaz(os.path.join(OUT_DIR, "test_haric_tutulacak.txt"), "\n".join(test["original"]).encode("utf-8"), args.yenile)

    print(f"Eğitim    : {len(egitim)} çift -> data/processed/egitim_gercek.csv")
    print(f"Doğrulama : {len(dogrulama)} çift -> data/processed/dogrulama_gercek.csv")
    print(f"Test      : {len(test)} çift -> data/processed/test_gercek.csv")
    print(test["test_turu"].value_counts().to_string())
    if not {"sayi_degismis", "eski_yeni_temiz"}.issubset(test):
        return
    ey = test[test["test_turu"] == "eski_yeni_kanun"]
    print(f"eski_yeni_kanun: tam {len(ey)}, temiz {int(ey['eski_yeni_temiz'].sum())} "
          f"(sayısı değişen {int(ey['sayi_degismis'].sum())} çift temiz raporda yok)")


if __name__ == "__main__":
    main()
