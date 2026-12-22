"""
Uygulamanın kullandığı modeli kayıtlı testlerde ölçer.
Eski eğitim dosyalarıyla v1 testleri arasında madde örtüşmesi vardır. Sonuçları sürüme göre yorumlayın.

Her testte dört sistem yan yana verilir:
  - "kopya"    : girdiyi aynen döndürmek (taban)
  - "sozluk"   : yalnız sözlük açıklaması (taban)
  - "ham"      : modelin ilk çıktısı
  - "korumalı" : kullanıcının ekranda gördüğü metin (anlam koruması, alternatif ve son koruma açık)

Ölçüler: SARI (0-100, ana ölçü; kopyalama düşük puan alır), Ateşman okunabilirliği, kopyalama oranı, uzunluk oranı,
isteğe bağlı BERTScore. Birim bazında kaynakta_kalan_% aynen kalan tüm çıktıları, korunan_% son kararı ret
olanları sayar. bos_ham_% ilk üretimi boş olan birimlerin oranıdır. Ölçüler hukuki doğruluğu kanıtlamaz.

Kullanım:
  python scripts/modeli_degerlendir.py                       # insan testleri (v1 ve v2)
  python scripts/modeli_degerlendir.py --test hepsi          # eski-yeni kanun testleri de
  python scripts/modeli_degerlendir.py --sinir 20            # her testten rastgele 20 çift, hızlı deneme
  python scripts/modeli_degerlendir.py --sadece-taban        # model yüklemeden
  python scripts/modeli_degerlendir.py --model hukuki_model_v2

Testler: tests/test_modeli_degerlendir.py
"""
import argparse
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from scripts.guvenli_yaz import csv_yaz  # noqa: E402
from src.dictionary_helper import LegalDictionaryHelper  # noqa: E402
from src.metrics import atesman_readability, calculate_sari, corpus_sari, _tokenize  # noqa: E402
from src.model import AKTIF_MODEL, HybridSimplifier  # noqa: E402

P = os.path.join(ROOT, "data", "processed")
TESTLER = {
    "insan": ["test_modern_insan.csv", "test_modern_insan_v2.csv"],
    "kanun": ["test_gercek.csv", "test_eski_yeni_v2.csv"],
}
TESTLER["hepsi"] = TESTLER["insan"] + TESTLER["kanun"]


def testleri_oku(dosyalar, sinir: int = 0, seed: int = 42) -> pd.DataFrame:
    parcalar = []
    for f in dosyalar:
        d = pd.read_csv(os.path.join(P, f), keep_default_na=False)
        d["test"] = d["test_turu"] if "test_turu" in d else os.path.splitext(f)[0]
        parcalar += [g.sample(min(sinir, len(g)), random_state=seed) if sinir else g for _, g in d.groupby("test")]
    return pd.concat(parcalar, ignore_index=True)[["test", "original", "simplified"]]


def summarize(name: str, src, preds, refs, bertscore: bool = False) -> dict:
    sari = corpus_sari(src, preds, refs)
    copy = []
    for s, p in zip(src, preds):
        st, pt = set(_tokenize(s)), _tokenize(p)
        copy.append(sum(t in st for t in pt) / len(pt) if pt else 0.0)
    row = {
        "sistem": name,
        "cift": len(src),
        "SARI": sari["sari"],
        "SARI_ekle": sari["add"],
        "SARI_koru": sari["keep"],
        "SARI_sil": sari["delete"],
        "Atesman_cikti": round(sum(atesman_readability(p)["score"] for p in preds) / len(preds), 1),
        "kopyalama_%": round(100 * sum(copy) / len(copy), 1),
        "uzunluk_orani": round(sum(len(p.split()) for p in preds) / sum(len(s.split()) for s in src), 2),
    }
    if bertscore:
        from src.metrics import calculate_bertscore
        row["BERTScore_F1"] = calculate_bertscore(refs, preds)["mean_f1"]
    return row


def uret(sadelestirici, kaynaklar, beams: int = 4) -> pd.DataFrame:
    """Kaynak başına ham ve korumalı çıktı. İkisi tek üretimden gelir."""
    satirlar, basla = [], time.monotonic()
    for i, kaynak in enumerate(kaynaklar, 1):
        r = sadelestirici.simplify(kaynak, max_length=256, num_beams=beams)
        d = r["sentence_details"]
        ilk = [x.get("first_model_output", x["model_output"]) for x in d]
        satirlar.append({
            "ham": "".join(a + ham for a, ham in zip(r["separators"], ilk)).strip(),
            "korumali": r["simplified_text"],
            "birim": len(d),
            "bos_ham": sum(not x.strip() for x in ilk),
            "kaynakta_kalan": sum(x["original"] == x["output"] for x in d),
            "alternatif": sum(bool(x.get("alternatif")) for x in d),
            "korunan": sum(x["status"] == "korundu" for x in d),
            "neden": " | ".join(x["reason"] for x in d if x["reason"]),
        })
        gecen = time.monotonic() - basla
        print(f"\r{i}/{len(kaynaklar)}  kalan ~{gecen / i * (len(kaynaklar) - i) / 60:.1f} dk ", end="", flush=True)
    print()
    return pd.DataFrame(satirlar)


def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=AKTIF_MODEL, help=f"Model klasörü (varsayılan: uygulamadaki {AKTIF_MODEL})")
    ap.add_argument("--test", choices=TESTLER, default="insan")
    ap.add_argument("--sinir", type=int, default=0, help="Her testten en fazla bu kadar çift (0: hepsi)")
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--sadece-taban", action="store_true")
    args = ap.parse_args(argv)

    df = testleri_oku(TESTLER[args.test], args.sinir)
    helper = LegalDictionaryHelper()
    df["kopya"] = df["original"]
    df["sozluk"] = [helper.replace_terms(s) for s in df["original"]]
    sistemler = ["kopya", "sozluk"]

    if not args.sadece_taban:
        path = args.model if os.path.isabs(args.model) else os.path.join(ROOT, args.model)
        if not os.path.isdir(path):
            raise SystemExit(f"Model klasörü yok: {path}")
        h = HybridSimplifier(model_name_or_path=path, dictionary_helper=helper)
        if not h.simplifier.is_loaded:
            raise SystemExit(f"Model yüklenemedi: {h.simplifier.load_error}")
        ad = os.path.basename(os.path.normpath(path))
        print(f"Model: {ad}")
        df = pd.concat([df, uret(h, df["original"], args.beams)], axis=1)
        sistemler += ["ham", "korumali"]
        for s in ("ham", "korumali"):
            df[f"sari_{s}"] = [calculate_sari(k, c, [r])["sari"] for k, c, r in zip(df["original"], df[s], df["simplified"])]
        out = os.path.join(P, f"tahminler_{ad}_{args.test}{f'_ilk{args.sinir}' if args.sinir else ''}.csv")
        csv_yaz(df.drop(columns=["kopya", "sozluk"]), out, yenile=True)  # önceki ölçüm tarihli kopyada kalır
        print(f"Tahminler: {out}")

    sonuc = []
    for test, g in df.groupby("test", sort=False):
        kaynak, ref = g["original"].tolist(), g["simplified"].tolist()
        for s in sistemler:
            satir = {"test": test, **summarize(s, kaynak, g[s].tolist(), ref, args.bertscore)}
            if s == "korumali":
                for ad in ("kaynakta_kalan", "korunan", "alternatif", "bos_ham"):
                    satir[f"{ad}_%"] = round(100 * g[ad].sum() / g["birim"].sum(), 1) if g["birim"].sum() else None
            sonuc.append(satir)
        sonuc.append({"test": test, **summarize("(insan referansı)", kaynak, ref, ref)})
    tablo = pd.DataFrame(sonuc)
    print()
    print(tablo.to_string(index=False, na_rep="-"))
    return tablo


if __name__ == "__main__":
    main()
