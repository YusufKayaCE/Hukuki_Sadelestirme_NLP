"""
Sadeleştirme modelini eğitime hiç girmemiş gerçek test kümesinde (data/processed/test_gercek.csv)
değerlendirir. Sonuçlar test türüne göre ayrı ayrı da verilir (eski_yeni_kanun / altin_modern).

Metrikler:
  - SARI (ana metrik, 0-100): kaynak + çıktı + insan referansı birlikte. Kopyalama düşük puan alır.
  - Ateşman okunabilirliği: kaynak -> çıktı (referansın değeri de gösterilir)
  - Kopyalama oranı: çıktı kelimelerinin kaynakta aynen geçme oranı
  - Uzunluk oranı
  - (isteğe bağlı) BERTScore: çıktı <-> referans

Karşılaştırma için iki taban çizgisi de hesaplanır:
  - "kopya": girdiyi aynen döndürmek
  - "sozluk": yalnızca sözlük açıklama modu

Kullanım:
  python scripts/modeli_degerlendir.py                          # hukuki_model_v4 > v3 > v2 > hukuki_model
  python scripts/modeli_degerlendir.py --model hukuki_model --bertscore
  python scripts/modeli_degerlendir.py --sadece-taban            # model yüklemeden yalnızca taban çizgileri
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

from src.dictionary_helper import LegalDictionaryHelper  # noqa: E402
from src.metrics import atesman_readability, calculate_sari, corpus_sari, _tokenize  # noqa: E402

TEST = os.path.join(ROOT, "data", "processed", "test_gercek.csv")


def summarize(name: str, src, preds, refs, bertscore: bool = False) -> dict:
    sari = corpus_sari(src, preds, refs)
    copy = []
    for s, p in zip(src, preds):
        st, pt = set(_tokenize(s)), _tokenize(p)
        copy.append(sum(t in st for t in pt) / len(pt) if pt else 0.0)
    row = {
        "sistem": name,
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="Model klasörü (varsayılan: hukuki_model_v4 > v3 > v2 > hukuki_model)")
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--sadece-taban", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(TEST):
        raise SystemExit("test_gercek.csv yok. Önce: python scripts/kanun_paralel_veri_indir.py && python scripts/sade_veri_hazirla.py")
    df = pd.read_csv(TEST)
    if "test_turu" not in df:
        df["test_turu"] = "hepsi"
    src, refs = df["original"].tolist(), df["simplified"].tolist()
    print(f"Test kümesi: {len(df)} çift | Kaynak Ateşman ort.: "
          f"{sum(atesman_readability(s)['score'] for s in src) / len(src):.1f} | Referans Ateşman ort.: "
          f"{sum(atesman_readability(r)['score'] for r in refs) / len(refs):.1f}")

    helper = LegalDictionaryHelper()
    turler = df["test_turu"].tolist()
    results = []

    def ekle(name, preds):
        results.append({"test": "TÜMÜ", **summarize(name, src, preds, refs, args.bertscore)})
        for t in sorted(set(turler)):
            idx = [i for i, x in enumerate(turler) if x == t]
            if len(set(turler)) > 1:
                results.append({"test": t, **summarize(name, [src[i] for i in idx], [preds[i] for i in idx],
                                                       [refs[i] for i in idx], args.bertscore)})

    ekle("kopya (taban)", src)
    ekle("sozluk (taban)", [helper.replace_terms(s) for s in src])

    if not args.sadece_taban:
        from src.model import LegalTextSimplifier

        path = args.model
        if path is None:
            for aday in ("hukuki_model_v4", "hukuki_model_v3", "hukuki_model_v2", "hukuki_model"):
                path = os.path.join(ROOT, aday)
                if os.path.isdir(path):
                    break
        model = LegalTextSimplifier(model_name_or_path=path)
        if not model.is_loaded:
            raise SystemExit(f"Model yüklenemedi: {model.load_error}")
        t0 = time.time()
        # Cümle cümle sadeleştir (çok cümleli girdilerde cümle düşmesin)
        preds = model.simplify_sentencewise(src, batch_size=args.batch, num_beams=args.beams)
        dt = time.time() - t0
        print(f"Üretim süresi: {dt:.1f} sn ({dt / len(src):.2f} sn/cümle, cihaz: {model.device})")
        ekle(f"model ({os.path.basename(path.rstrip('/'))})", preds)

        out = os.path.join(ROOT, "data", "processed", f"tahminler_{os.path.basename(path.rstrip('/'))}.csv")
        pd.DataFrame({
            "test_turu": turler, "original": src, "reference": refs, "prediction": preds,
            "sari": [calculate_sari(s, p, [r])["sari"] for s, p, r in zip(src, preds, refs)],
        }).to_csv(out, index=False)
        print(f"Tahminler: {out}")

    print()
    print(pd.DataFrame(results).sort_values(["test", "sistem"], kind="stable").to_string(index=False))


if __name__ == "__main__":
    main()
