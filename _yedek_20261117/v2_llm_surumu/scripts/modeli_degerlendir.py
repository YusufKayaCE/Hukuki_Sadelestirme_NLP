"""
Sadeleştirme modelini eğitime hiç girmemiş altın test kümesinde değerlendirir.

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
  python scripts/modeli_degerlendir.py                          # hukuki_model_v2 varsa onu, yoksa hukuki_model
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

TEST = os.path.join(ROOT, "data", "processed", "test_sade_altin.csv")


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
    ap.add_argument("--model", default=None, help="Model klasörü (varsayılan: hukuki_model_v2, yoksa hukuki_model)")
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--sadece-taban", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(TEST)
    src, refs = df["original"].tolist(), df["simplified"].tolist()
    print(f"Test kümesi: {len(df)} çift | Kaynak Ateşman ort.: "
          f"{sum(atesman_readability(s)['score'] for s in src) / len(src):.1f} | Referans Ateşman ort.: "
          f"{sum(atesman_readability(r)['score'] for r in refs) / len(refs):.1f}")

    helper = LegalDictionaryHelper()
    results = [
        summarize("kopya (taban)", src, src, refs, args.bertscore),
        summarize("sozluk (taban)", src, [helper.replace_terms(s) for s in src], refs, args.bertscore),
    ]

    if not args.sadece_taban:
        from src.model import LegalTextSimplifier

        path = args.model
        if path is None:
            path = os.path.join(ROOT, "hukuki_model_v2")
            if not os.path.isdir(path):
                path = os.path.join(ROOT, "hukuki_model")
        model = LegalTextSimplifier(model_name_or_path=path)
        if not model.is_loaded:
            raise SystemExit(f"Model yüklenemedi: {model.load_error}")
        t0 = time.time()
        preds = model.simplify_batch(src, batch_size=args.batch, num_beams=args.beams)
        dt = time.time() - t0
        print(f"Üretim süresi: {dt:.1f} sn ({dt / len(src):.2f} sn/cümle, cihaz: {model.device})")
        results.append(summarize(f"model ({os.path.basename(path.rstrip('/'))})", src, preds, refs, args.bertscore))

        out = os.path.join(ROOT, "data", "processed", f"tahminler_{os.path.basename(path.rstrip('/'))}.csv")
        pd.DataFrame({
            "original": src, "reference": refs, "prediction": preds,
            "sari": [calculate_sari(s, p, [r])["sari"] for s, p, r in zip(src, preds, refs)],
        }).to_csv(out, index=False)
        print(f"Tahminler: {out}")

    print()
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
