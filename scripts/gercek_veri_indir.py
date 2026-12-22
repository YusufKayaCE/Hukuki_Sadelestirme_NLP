"""
Gercek (insan yazimi) Turkce hukuk verisi indirme ve egitim kumesi olusturma.

Sentetik / kural tabanli hedef metin URETMEZ. Yalnizca insanlarin yazdigi
kaynak -> sade/ozet ciftlerini toplar:

1. Yargitay karar ozetleri (altaidevorg/turkish-yargitay-ruling-summarizations, ~5.5K)
   Kararin tam metni -> hukukcularin yazdigi "OZET" paragrafi. Ozetler kisa ve
   cogunlukla oz Turkce ile yazilmistir (orn. "basit yargilama yontemi").
2. Altin standart kanun maddesi ciftleri (src/altin_ciftler.py icindeki 17 cift).
3. Hukuk terimleri sozlugu (istaken/turkish-legal-terms-dictionary, CC0) - egitim
   cifti degil; terim aciklamalarini zenginlestirmek icin data/external altina indirilir.

Kullanim:
    python scripts/gercek_veri_indir.py
    python scripts/gercek_veri_indir.py --max-source-words 400
"""

import argparse
import json
import os
import re
import sys
import urllib.request
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from scripts.guvenli_yaz import YARDIM, csv_yaz
from src.metrics import atesman_readability

SOURCES = {
    "yargitay_ozet": {
        "url": "https://huggingface.co/datasets/altaidevorg/turkish-yargitay-ruling-summarizations/resolve/main/yargitay_data.jsonl",
        "file": "yargitay_ozet.jsonl",
    },
    "terim_sozlugu": {
        "url": "https://huggingface.co/datasets/istaken/turkish-legal-terms-dictionary/resolve/main/turkish-legal-terms-dictionary.csv",
        "file": "hukuk_terimleri_sozlugu.csv",
    },
}

EXTERNAL_DIR = os.path.join(PROJECT_ROOT, "data", "external")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "data", "processed", "real_training_pairs.csv")

LOWER = "a-zçğıöşüâîû"


def download(url: str, target: str) -> str:
    """Dosya zaten varsa tekrar indirmez."""
    if os.path.exists(target) and os.path.getsize(target) > 0:
        print(f"[VAR] {os.path.basename(target)}")
        return target
    print(f"[INDIRILIYOR] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = target + ".tmp"
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, target)
    return target


def clean_ocr_text(text: str) -> str:
    """Kaynak metindeki dizgi/OCR artiklarini temizler (orn. 'ba,sit' -> 'basit', 'a.dli' -> 'adli')."""
    text = text.replace(" ", " ")
    # 'uygula,-nır' -> 'uygulanır' (satir sonu tirelemesi kalintisi)
    text = re.sub(rf"(?<=[{LOWER}]),-\s*(?=[{LOWER}])", "", text)
    # 'ba,sit' -> 'basit': iki kucuk harf arasinda bosluksuz virgul Turkcede gecerli degildir
    text = re.sub(rf"(?<=[{LOWER}]),(?=[{LOWER}])", "", text)
    # 'a.dli' -> 'adli': kelime basindaki tek harf + nokta + kelime devami
    text = re.sub(rf"\b([{LOWER}])\.(?=[{LOWER}]{{3,}})", r"\1", text)
    # 'gerekir.Kendi' / 'için;Gerçek' -> noktalamadan sonra eksik bosluk
    text = re.sub(rf"(?<=[{LOWER}])([.;])(?=[A-ZÇĞİÖŞÜ])", r"\1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_summary(summary: str) -> str:
    summary = re.sub(r"^\s*ÖZET\s*:\s*", "", summary, flags=re.IGNORECASE)
    summary = clean_ocr_text(summary)
    # Sondaki kanun atif listesi: "(1163 SK m. 99; HUMK m 176/11, 432/1)"
    summary = re.sub(r"\s*\([^()]*\b(?:m\.?|md\.?|madde)\s*\d[^()]*\)\s*\.?$", "", summary, flags=re.IGNORECASE)
    return summary.strip()


def clean_full_text(text: str) -> str:
    text = re.sub(r"^\s*YARGITAY KARARI\s*", "", text)
    return clean_ocr_text(text)


def build_yargitay_pairs(path: str, max_source_words: int) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    pairs = []
    skipped = 0
    for r in rows:
        source = clean_full_text(r.get("full_text") or "")
        target = clean_summary(r.get("summary") or "")
        src_words, tgt_words = len(source.split()), len(target.split())
        # Bos, cok kisa ya da kaynaktan uzun "ozet"ler egitime zarar verir
        if src_words < 30 or tgt_words < 5 or tgt_words >= src_words:
            skipped += 1
            continue
        if max_source_words and src_words > max_source_words:
            skipped += 1
            continue
        pairs.append({
            "original": source,
            "simplified": target,
            "source": f"Yargitay Ozet ({(r.get('info') or '').strip()})",
            "category": "yargi_karari",
            "pair_type": "insan_yazimi",
            "task": "ozetleyerek_sadelestirme",
        })
    print(f"[YARGITAY] {len(rows)} kayit okundu, {len(pairs)} cift alindi, {skipped} elendi.")
    return pairs


def build_gold_pairs() -> List[Dict]:
    from src.altin_ciftler import CIFTLER

    return [{
        "original": ozgun,
        "simplified": sade,
        "source": "Altin Standart (Dogrulanmis Kanun Cifti)",
        "category": alan,
        "pair_type": "insan_yazimi",
        "task": "cumle_sadelestirme",
    } for ozgun, sade, alan, _ in CIFTLER]


def main():
    parser = argparse.ArgumentParser(description="Gercek hukuk verisi indirici")
    parser.add_argument("--max-source-words", type=int, default=0,
                        help="Bu kelime sayisindan uzun kararlari ele (0 = eleme yok). "
                             "mT5 icin ~400 kelime yaklasik 512-768 token eder.")
    parser.add_argument("--yenile", action="store_true", help=YARDIM)
    args = parser.parse_args()

    os.makedirs(EXTERNAL_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    yargitay_path = download(SOURCES["yargitay_ozet"]["url"], os.path.join(EXTERNAL_DIR, SOURCES["yargitay_ozet"]["file"]))
    download(SOURCES["terim_sozlugu"]["url"], os.path.join(EXTERNAL_DIR, SOURCES["terim_sozlugu"]["file"]))

    pairs = build_gold_pairs() + build_yargitay_pairs(yargitay_path, args.max_source_words)
    df = pd.DataFrame(pairs).drop_duplicates(subset=["original"]).reset_index(drop=True)

    df["readability_original"] = df["original"].map(lambda t: atesman_readability(t)["score"])
    df["readability_simplified"] = df["simplified"].map(lambda t: atesman_readability(t)["score"])
    df["readability_gain"] = (df["readability_simplified"] - df["readability_original"]).round(2)

    csv_yaz(df, OUTPUT_CSV, args.yenile, encoding="utf-8-sig")

    print("=" * 60)
    print(f"[KAYDEDILDI] {OUTPUT_CSV}")
    print(f"Toplam cift: {len(df)}")
    print(df.groupby("task").size().to_string())
    print(f"Ortalama Atesman (kaynak -> hedef): {df['readability_original'].mean():.1f} -> {df['readability_simplified'].mean():.1f}")
    print(f"Hedefi kaynaktan daha okunakli cift orani: %{(df['readability_gain'] > 0).mean() * 100:.1f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
