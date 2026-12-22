"""
Claude API ile "orijinal hukuki cümle -> sade Türkçe" eğitim çiftleri üretir.

Neden: Eski eğitim verisi (data/raw/training_pairs.csv) sözlük kurallarıyla üretilmişti ve
çiftlerin %79'unda metni daha da zorlaştırıyordu. Bu betik gerçek bir sadeleştirme
verisi oluşturur: her kaynak cümle için anlamı, süreleri, cezaları ve tarafları koruyan,
kısa cümleli, günlük Türkçe bir karşılık yazdırır ve otomatik kalite filtresinden geçirir.

Kaynak cümleler:
  1. data/raw/training_pairs.csv  -> kanun maddeleri ve hukuk metinleri (~4.200)
  2. data/external/yargitay_ozet.jsonl -> Yargıtay kararlarından rastgele cümleler (--yargitay N)
Test kümesindeki cümleler (data/processed/test_haric_tutulacak.txt) ATLANIR.

Çıktılar:
  data/processed/sade_llm_ham.jsonl      : API yanıtları (kaldığı yerden devam için)
  data/processed/sade_llm_egitim.csv     : Filtreden geçen eğitim çiftleri

Gereksinim:
  pip install anthropic pandas
  API anahtarı: ANTHROPIC_API_KEY ortam değişkeni (veya `ant auth login` profili).

Kullanım:
  python scripts/llm_ile_sade_veri_uret.py --deneme 40          # önce küçük deneme (birkaç kuruş)
  python scripts/llm_ile_sade_veri_uret.py --yargitay 3000       # tam üretim
  python scripts/llm_ile_sade_veri_uret.py --sadece-filtre       # API çağırmadan filtreyi yeniden uygula

Maliyet tahmini (claude-opus-5-5, ~7.000 cümle): yaklaşık 15-20 USD.
--model claude-sonnet-5-5 ile yaklaşık yarısı.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.metrics import atesman_readability  # noqa: E402
from src.preprocessor import split_sentences  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw", "training_pairs.csv")
YARGITAY = os.path.join(ROOT, "data", "external", "yargitay_ozet.jsonl")
EXCLUDE = os.path.join(ROOT, "data", "processed", "test_haric_tutulacak.txt")
RAW_OUT = os.path.join(ROOT, "data", "processed", "sade_llm_ham.jsonl")
CSV_OUT = os.path.join(ROOT, "data", "processed", "sade_llm_egitim.csv")

SYSTEM_PROMPT = """Sen Türk hukukunu iyi bilen ve hukuki metinleri halkın anlayacağı dile çeviren bir editörsün.

Görevin: Sana verilen her hukuki metni, hukuk eğitimi almamış bir vatandaşın tek okuyuşta anlayacağı sade Türkçeye çevirmek.

Kurallar:
- Anlamı birebir koru. Hiçbir hak, yükümlülük, koşul, istisna, süre, ceza miktarı, oran, sayı, madde/fıkra atfı veya taraf düşmemeli ya da değişmemeli. Yeni bilgi ekleme, yorum yapma, örnek verme.
- Eski ve ağdalı kelimeleri günlük karşılıklarıyla değiştir (müstecir -> kiracı, muaccel -> ödeme zamanı gelmiş, temerrüt -> borcunu zamanında ödememe, ifa etmek -> yerine getirmek, hükmolunur -> verilir).
- Herkesin bildiği hukuki kelimeleri (mahkeme, dava, hapis cezası, sanık, mirasçı, kira, sözleşme) olduğu gibi bırak.
- Uzun cümleleri gerekirse 2-3 kısa cümleye böl. Edilgen yapıları mümkünse etken yap.
- Metnin başındaki fıkra numarasını ("(2)", "(3)" gibi) çıktıya yazma; metin içindeki madde/fıkra atıflarını koru.
- Metin zaten sadeyse yalnızca küçük düzeltmeler yap; gereksiz yere uzatma.
- Metin kanun başlığı, madde numarası, "(Mülga ...)" gibi anlamlı cümle içermeyen bir parçaysa "atla": true döndür.
- Sadece Türkçe yaz."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "sonuclar": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "atla": {"type": "boolean"},
                    "sade": {"type": "string"},
                },
                "required": ["id", "atla", "sade"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["sonuclar"],
    "additionalProperties": False,
}

NOISE = re.compile(r"Mülga|\(Değişik|\(Ek:|^\s*\d+\s*$|^[A-ZÇĞİÖŞÜ\s,'’-]{15,}$")
NUMBER_WORDS = {
    "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on", "yirmi", "otuz",
    "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan", "yüz", "bin", "yarı", "yarısı",
    "üçte", "dörtte", "altıda", "ikinci", "üçüncü", "birinci",
}


# ---------------------------------------------------------------------------
# Kaynak cümleler
# ---------------------------------------------------------------------------
def load_sources(n_yargitay: int, seed: int = 42) -> List[Dict[str, str]]:
    exclude = set()
    if os.path.exists(EXCLUDE):
        exclude = set(open(EXCLUDE, encoding="utf-8").read().splitlines())

    items: List[Dict[str, str]] = []
    raw = pd.read_csv(RAW)
    raw = raw[~raw["source"].astype(str).str.startswith("Altin")]
    for text, src in zip(raw["original"].astype(str), raw["source"].astype(str)):
        text = re.sub(r"\s+", " ", text).strip()
        n_words = len(text.split())
        if text in exclude or n_words < 8 or n_words > 90 or NOISE.search(text):
            continue
        items.append({"original": text, "source": src})

    if n_yargitay > 0 and os.path.exists(YARGITAY):
        rng = random.Random(seed)
        sentences: List[str] = []
        with open(YARGITAY, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                full = json.loads(line).get("full_text") or ""
                full = re.sub(r"^\s*YARGITAY KARARI\s*", "", full)
                for s in split_sentences(re.sub(r"\s+", " ", full)):
                    w = len(s.split())
                    if 12 <= w <= 70 and not NOISE.search(s) and s.endswith("."):
                        sentences.append(s)
        rng.shuffle(sentences)
        seen = {i["original"] for i in items}
        for s in sentences:
            if len([i for i in items if i["source"] == "Yargitay karar cumlesi"]) >= n_yargitay:
                break
            if s not in seen and s not in exclude:
                seen.add(s)
                items.append({"original": s, "source": "Yargitay karar cumlesi"})
    elif n_yargitay > 0:
        print(f"[UYARI] {YARGITAY} bulunamadı; önce `python scripts/gercek_veri_indir.py` çalıştırın.")

    # Kararlı kimlik: aynı cümle her çalıştırmada aynı id'yi alır (devam edebilmek için)
    items = sorted({i["original"]: i for i in items}.values(), key=lambda x: x["original"])
    for k, it in enumerate(items):
        it["id"] = k
    return items


# ---------------------------------------------------------------------------
# API çağrısı
# ---------------------------------------------------------------------------
def call_batch(client, model: str, batch: List[Dict[str, str]]) -> List[Dict]:
    import anthropic

    payload = "\n".join(json.dumps({"id": it["id"], "metin": it["original"]}, ensure_ascii=False) for it in batch)
    user = (
        "Aşağıdaki her satır bir JSON nesnesidir (id, metin). Her metni kurallara göre sadeleştir "
        "ve aynı id ile döndür.\n\n" + payload
    )
    for attempt in range(4):
        try:
            resp = client.beta.messages.create(
                model=model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            if resp.stop_reason == "refusal":
                print(f"[UYARI] Model bu grubu reddetti (id {batch[0]['id']}-{batch[-1]['id']}); atlanıyor.")
                return []
            if resp.stop_reason == "max_tokens":
                raise ValueError("Yanıt max_tokens sınırında kesildi")
            text = next(b.text for b in resp.content if b.type == "text")
            return json.loads(text)["sonuclar"]
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
            wait = 2 ** attempt * 5
            print(f"[TEKRAR] {type(e).__name__}; {wait} sn bekleniyor")
            time.sleep(wait)
        except (json.JSONDecodeError, StopIteration, ValueError) as e:
            print(f"[TEKRAR] Yanıt ayrıştırılamadı ({e})")
    return []


def generate(items: List[Dict[str, str]], model: str, batch_size: int, workers: int) -> None:
    import anthropic

    client = anthropic.Anthropic()
    done = set()
    if os.path.exists(RAW_OUT):
        with open(RAW_OUT, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["original"])
                except Exception:
                    pass
    todo = [it for it in items if it["original"] not in done]
    print(f"Toplam {len(items)} cümle; {len(done)} tanesi daha önce işlenmiş; {len(todo)} işlenecek.")
    if not todo:
        return

    by_id = {it["id"]: it for it in todo}
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    os.makedirs(os.path.dirname(RAW_OUT), exist_ok=True)
    finished = 0
    with open(RAW_OUT, "a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(call_batch, client, model, b): b for b in batches}
        for fut in as_completed(futures):
            for r in fut.result():
                it = by_id.get(r.get("id"))
                if it is None:
                    continue
                rec = {**it, "simplified": r.get("sade", "").strip(), "skip": bool(r.get("atla")), "model": model}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            if finished % 10 == 0 or finished == len(batches):
                print(f"  {finished}/{len(batches)} grup tamamlandı")


# ---------------------------------------------------------------------------
# Kalite filtresi
# ---------------------------------------------------------------------------
def _numbers(text: str) -> set:
    text = re.sub(r"^\s*\(\d+\)\s*", "", text)  # baştaki fıkra numarası sayılmaz
    low = text.replace("İ", "i").replace("I", "ı").lower().replace("yarısı", "yarı")
    digits = set(re.findall(r"\d+", low))
    words = {w for w in re.findall(r"[a-zçğıöşü]+", low) if w in NUMBER_WORDS}
    return digits | words


def quality_filter() -> pd.DataFrame:
    rows = [json.loads(l) for l in open(RAW_OUT, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows).drop_duplicates(subset=["original"], keep="last")
    n0 = len(df)
    df = df[~df["skip"] & (df["simplified"].str.len() > 0)]
    df = df[df["original"].str.strip() != df["simplified"].str.strip()]

    o_len = df["original"].str.split().str.len()
    s_len = df["simplified"].str.split().str.len()
    ratio = s_len / o_len
    df = df[(ratio >= 0.35) & (ratio <= 1.6)]

    # Sayılar / süreler / cezalar korunmuş olmalı (hukuki anlam güvencesi)
    keep_num = [_numbers(o) <= _numbers(s) | {"bir"} for o, s in zip(df["original"], df["simplified"])]
    df = df[keep_num]

    df["readability_original"] = df["original"].map(lambda t: atesman_readability(t)["score"])
    df["readability_simplified"] = df["simplified"].map(lambda t: atesman_readability(t)["score"])
    df["readability_gain"] = (df["readability_simplified"] - df["readability_original"]).round(2)
    # Okunabilirliği belirgin biçimde düşüren çıktılar atılır. Ateşman uzun kelimeleri
    # cezalandırdığı için ("ispat" -> "kanıtlamak") küçük düşüşlere izin verilir.
    df = df[df["readability_gain"] > -10]

    df["pair_type"] = "llm_sadelestirme"
    df["task"] = "cumle_sadelestirme"
    cols = ["original", "simplified", "source", "pair_type", "task",
            "readability_original", "readability_simplified", "readability_gain", "model"]
    df = df[cols].reset_index(drop=True)
    df.to_csv(CSV_OUT, index=False)
    print(f"Filtre: {n0} yanıt -> {len(df)} eğitim çifti ({CSV_OUT})")
    print(f"Ortalama Ateşman: {df['readability_original'].mean():.1f} -> {df['readability_simplified'].mean():.1f}")
    print(f"Okunabilirliği artan çift oranı: %{(df['readability_gain'] > 0).mean() * 100:.0f}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--yargitay", type=int, default=3000, help="Yargıtay kararlarından alınacak cümle sayısı")
    ap.add_argument("--deneme", type=int, default=0, help="Yalnızca ilk N cümleyi işle (deneme)")
    ap.add_argument("--grup", type=int, default=20, help="Bir API isteğindeki cümle sayısı")
    ap.add_argument("--paralel", type=int, default=4, help="Eşzamanlı istek sayısı")
    ap.add_argument("--sadece-filtre", action="store_true")
    args = ap.parse_args()

    if not args.sadece_filtre:
        items = load_sources(args.yargitay)
        if args.deneme:
            items = random.Random(0).sample(items, min(args.deneme, len(items)))
        generate(items, args.model, args.grup, args.paralel)
    if os.path.exists(RAW_OUT):
        quality_filter()


if __name__ == "__main__":
    main()
