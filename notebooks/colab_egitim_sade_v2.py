# %% [markdown]
# # Hukuki Metin Sadeleştirme – Modern kanun dili → sade Türkçe deneyi (E1 / E2 / E3 / E4), mT5 (Google Colab)
#
# Spec: `.scratch/modern-sadelestirme-deneyi/spec.md` (S1–S21, S38). 3. tur defteri: `colab_egitim_sade_v2_3tur_yedek.py`.
#
# **Deneyler (S16)** – Hücre 3'te `DENEY` seçilir, her deney ayrı çalıştırılır:
# - **E0:** mevcut `hukuki_model_v3`; yeniden eğitilmez, Hücre 9'da aynı testlerde ölçülür.
# - **E1:** yalnız sentetik modern→sade çiftler (`sadeleştir: `) → `hukuki_model_e1`.
# - **E2:** sentetik + eski→yeni kanun çiftleri `modernleştir: ` ön ekiyle, sentetiğin en fazla %30'u (S4) → `hukuki_model_e2`.
# - **E3 (S38, E1/E2 sonrası, önceden kayıtlı):** sentetik + eski→yeni çiftleri `sadeleştir: ` ön ekiyle (sentetiğin en
#   fazla %30'u); sayıları ya da olumsuzluk sayısı değişen eski→yeni çiftler eğitime girmez. Sabır 3 → `hukuki_model_e3`.
# - **E4 (S38, önceden kayıtlı):** E3 gibi, ama eski→yeni verisi `egitim_gercek_v2.csv` (TTK 300 sınırı ve neredeyse kopya
#   filtresi yok, 1.466 çift) ve %30 sınırı yok → `hukuki_model_e4`. Karar yalnız v2 testleriyle (aşağıda), E3'e göre.
#
# **Veri:** `sentetik_modern_sade.csv` = hakem zincirinden geçen dış üretim çiftleri (S38; eğitim 2.395, doğrulama 300),
# tümü kullanılır (sınır yok). Yargıtay özet görevi yok (S5).
#
# **Doğrulama (S8, S9):** `val_modern` (sentetik doğrulama, 300) model seçimini yapar; `val_eski_yeni` (137) yalnız izlenir.
# Seçim skoru = val_modern SARI; sayı koruma < %98 ise −5, olumsuzluk sayısını değiştiren (ekleyen ya da silen)
# çıktılar referanstakinden fazlaysa fazlası kadar −1. Erken durdurma bu skora göre (sabır E1/E2'de 2, E3'te 3; eşik 0,5);
# değerlendirme yarım epoch'ta bir (S11).
#
# **Üretim (S6):** tek `URETIM_AYARLARI` doğrulamada, testte ve kaydedilen modelde (uygulama) aynı.
# `encoder_no_repeat_ngram_size` kapalı. Kısa çıktıda kaynağı döndüren eski fallback yok: bu çıktılar işaretlenip sayılır.
#
# **Test (S3, S7, S20):** `test_modern_insan.csv` (128 insan onaylı çift; SHA-256 doğrulanır) birincil test.
# `test_gercek.csv`: 17 altın çift ve eski_yeni (tam 213 / temiz). E0 ve Drive'daki tüm deneyler aynı ayarlarla yan yana;
# daha önce kaydedilmiş test tahminleri (aynı test satırları) yeniden üretilmez, dosyadan okunur. Kazanan kuralı raporlanır.
# Test yalnız eğitim bittikten sonra bir kez ölçülür; ayar seçimi teste bakılarak yapılmaz.
# **v2 testleri (E4 kararı):** `test_modern_insan_v2.csv` (insan onaylı, hiçbir modelin eğitimine girmemiş maddeler) ve
# `test_eski_yeni_v2.csv` (551/554/556 KHK → 6769; 443 çift). İkisinin SHA-256'sı CONFIG'de; v1 testleri bilgi amaçlı.
# Kayıtlı tahminler cümle düzeyinde okunur: eski modeller yalnız yeni test cümlelerini üretir.
#
# **Drive'a yükle (MyDrive/hukuki_sadelestirme/):** `sentetik_modern_sade.csv`, `egitim_gercek.csv`, `dogrulama_gercek.csv`,
# `test_gercek.csv`, `test_modern_insan.csv`, `scripts/sade_filtreler.py`. E0 için Drive'da `hukuki_model_v3/` bulunmalı.
#
# **Colab:** GPU A100 ya da L4 önerilir (doğrulama ışın aramasıyla üretir).

# %%
# Hücre 1: GPU kontrolü
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %%
# Hücre 2: Paket kurulumu
!pip install -q "transformers>=4.46" "datasets>=2.20" "accelerate>=0.33" sentencepiece bert-score

# %%
# Hücre 3: Ayarlar ve Google Drive
import os, re, sys, json, math, random, hashlib
from collections import Counter
import numpy as np
import pandas as pd
import torch
from google.colab import drive

drive.mount("/content/drive")

DENEY = "E4"   # "E1": yalnız sentetik | "E2": + %30 eski->yeni `modernleştir:` | "E3": + %30 eski->yeni `sadeleştir:`
               # | "E4": + tüm egitim_gercek_v2 `sadeleştir:`
DENEYLER = ("E1", "E2", "E3", "E4")       # sadelik sırası (S20 eşitlik kuralı)
assert DENEY in DENEYLER

CONFIG = {
    "MODEL_NAME": "google/mt5-base",      # S10
    "TASK_PREFIX": "sadeleştir: ",        # Streamlit arayüzü (src/model.py) aynı ön eki kullanır
    "MODERN_PREFIX": "modernleştir: ",    # S4: eski->yeni yardımcı görev (yalnız E2)
    # eski->yeni eğitim çifti <= sentetik eğitim × oran; None = sınır yok (E4), 0 = eski->yeni yok (E1)
    "ESKI_YENI_ORANI": 0.30 if DENEY in ("E2", "E3") else (None if DENEY == "E4" else 0.0),
    "ESKI_YENI_DOSYA": "egitim_gercek_v2.csv" if DENEY == "E4" else "egitim_gercek.csv",
    # E3: eski->yeni çiftleri ana görevin ön ekiyle girer; sayısı ya da olumsuzluk sayısı değişen çiftler (kanun
    # değişikliğiyle anlamı değişmiş olabilir) atılır, model "sadeleştir" altında anlam değiştirmeyi öğrenmesin.
    "ESKI_YENI_ONEK": "sadeleştir: " if DENEY in ("E3", "E4") else "modernleştir: ",
    "ESKI_YENI_SUZ": DENEY in ("E3", "E4"),
    "MAX_INPUT_LENGTH": 256,
    "MAX_TARGET_LENGTH": 256,
    "BATCH_SIZE": 8,
    "GRAD_ACCUM": 2,                      # Efektif batch = 16
    "LEARNING_RATE": 3e-4,                # S11 (Adafactor)
    "NUM_EPOCHS": 8,
    "WARMUP_ORANI": 0.05,
    "WEIGHT_DECAY": 0.01,
    "DROPOUT": 0.1,
    # S9: seçim skoruna göre. E3'te 3: E2 doğrulama kaybı ve SARI iyileşirken tek bir sayı koruma cezasıyla (−5) kesildi.
    "EARLY_STOP_PATIENCE": 3 if DENEY in ("E3", "E4") else 2,
    "EARLY_STOP_ESIGI": 0.5,
    "SAYI_KORUMA_ESIGI": 0.98,
    "SEED": 42,
    "SENTETIK_DOSYA": "sentetik_modern_sade.csv",
    "TEST_INSAN": "test_modern_insan.csv",
    "TEST_INSAN_SHA256": "8334c0158df378100cad827ff0d348b6eec56eabce175e37ac4b633b8dfd891c",   # S3: dondurulmuş
    # v2 testleri (S38, E4 kararı), dondurulmuş: insan v2 124 çift (2026-12-14), eski_yeni v2 443 çift.
    "TEST_INSAN_V2": "test_modern_insan_v2.csv",
    "TEST_INSAN_V2_SHA256": "c5982969e56a5f839f9ceef6d7efc8c0d8b38e625c175bf1eaf8bd16ff01eee2",
    "TEST_EY_V2": "test_eski_yeni_v2.csv",
    "TEST_EY_V2_SHA256": "6fc4c077e8d1a35a5bba7cfda9052e1a905848be9c30ddf6ec5b68a15d83cfd6",
    "DRIVE_DIR": "/content/drive/MyDrive/hukuki_sadelestirme",
}
# S6: tek üretim ayarı (doğrulama = test = uygulama). Alt sözcük düzeyindeki tekrar yasakları kapalı: hukuk metninde
# "birinci fıkrasının (a) bendi" gibi kalıplar meşru olarak tekrar eder; yasak, çıktıyı anlamı bozarak saptırır (H3).
URETIM_AYARLARI = dict(num_beams=4, max_length=CONFIG["MAX_TARGET_LENGTH"], early_stopping=True,
                       no_repeat_ngram_size=0, encoder_no_repeat_ngram_size=0, repetition_penalty=1.0, length_penalty=1.0)

D = CONFIG["DRIVE_DIR"]
CONFIG["OUTPUT_DIR"] = f"/content/checkpoints_{DENEY.lower()}"   # ara kontrol noktaları yerel diskte
CONFIG["FINAL_DIR"] = f"{D}/hukuki_model_{DENEY.lower()}"
E0_DIR = f"{D}/hukuki_model_v3"
DIGER_DIRLER = {e: f"{D}/hukuki_model_{e.lower()}" for e in DENEYLER if e != DENEY}
if os.path.exists(CONFIG["FINAL_DIR"]):
    raise FileExistsError(f"{CONFIG['FINAL_DIR']} zaten var. Üzerine yazmamak için adını değiştirin ya da silin.")

sys.path.insert(0, D)                     # sade_filtreler.py Drive'dan (testli tek kaynak: tests/test_sade_filtreler.py)
from sade_filtreler import sayilar, olumsuz

random.seed(CONFIG["SEED"]); np.random.seed(CONFIG["SEED"]); torch.manual_seed(CONFIG["SEED"])
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print("Deney:", DENEY, "->", CONFIG["FINAL_DIR"])
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "YOK")
print("bf16:", USE_BF16, "(T4'te False normaldir; mT5 fp16'da NaN verdiği için fp16 kullanılmaz)")

# %%
# Hücre 4: Veriyi yükle
def need(name):
    path = f"{D}/{name}"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} bulunamadı. Dosyayı Drive'da {D}/ klasörüne yükleyin.")
    return pd.read_csv(path, keep_default_na=False)

def temiz(df):
    df = df.copy()
    df["original"] = df["original"].astype(str).str.strip()
    df["simplified"] = df["simplified"].astype(str).str.strip()
    return df[(df["original"] != "") & (df["simplified"] != "")]

def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

# Testler (S3, S7): insan test seti özeti doğrulanır
insan_sha = sha256(f"{D}/{CONFIG['TEST_INSAN']}")
assert insan_sha == CONFIG["TEST_INSAN_SHA256"], f"{CONFIG['TEST_INSAN']} değişmiş (SHA-256 {insan_sha}); dosya donduruldu."
insan = temiz(need(CONFIG["TEST_INSAN"])).assign(test_turu="insan_modern", eski_yeni_temiz=False)
gercek = temiz(need("test_gercek.csv"))
gercek["eski_yeni_temiz"] = gercek["eski_yeni_temiz"].astype(str).eq("True")
TCOLS = ["original", "simplified", "test_turu", "eski_yeni_temiz"]
v2_parcalar = []
for ad, ozet, tur in [(CONFIG["TEST_INSAN_V2"], CONFIG["TEST_INSAN_V2_SHA256"], "insan_modern_v2"),
                      (CONFIG["TEST_EY_V2"], CONFIG["TEST_EY_V2_SHA256"], "eski_yeni_kanun_v2")]:
    if not os.path.exists(f"{D}/{ad}"):
        assert DENEY != "E4", f"E4 kararı v2 testleriyle verilir: {D}/{ad} yok."
        print(f"{ad} yok: v2 testi ölçülmeyecek.")
        continue
    gercek_ozet = sha256(f"{D}/{ad}")
    assert ozet and gercek_ozet == ozet, f"{ad}: SHA-256 {gercek_ozet} CONFIG'dekiyle aynı değil (ya da CONFIG boş)."
    t = temiz(need(ad)).assign(test_turu=tur)
    t["eski_yeni_temiz"] = t["eski_yeni_temiz"].astype(str).eq("True") if "eski_yeni_temiz" in t else False
    v2_parcalar.append(t[TCOLS])
test_df = pd.concat([insan[TCOLS], gercek[TCOLS]] + v2_parcalar, ignore_index=True)
test_set = set(test_df["original"])

def test_disi(df, ad):
    at = df["original"].isin(test_set)
    if at.any():
        print(f"{ad}: testle aynı {int(at.sum())} satır çıkarıldı.")
    return df[~at]

sent = test_disi(temiz(need(CONFIG["SENTETIK_DOSYA"])), CONFIG["SENTETIK_DOSYA"])
s_egitim = sent[sent["kume"] == "egitim"].assign(prefix=CONFIG["TASK_PREFIX"], kaynak_turu="sentetik_modern")
val_modern = sent[sent["kume"] == "dogrulama"].assign(prefix=CONFIG["TASK_PREFIX"], kaynak_turu="val_modern")
assert len(val_modern) >= 300, "S8: val_modern en az 300 çift olmalı"
val_eski_yeni = test_disi(temiz(need("dogrulama_gercek.csv")), "dogrulama_gercek") \
    .assign(prefix=CONFIG["TASK_PREFIX"], kaynak_turu="val_eski_yeni")

parcalar = [s_egitim]
if CONFIG["ESKI_YENI_ORANI"] != 0:
    ey = test_disi(temiz(need(CONFIG["ESKI_YENI_DOSYA"])), CONFIG["ESKI_YENI_DOSYA"])
    if CONFIG["ESKI_YENI_SUZ"]:
        ayni = ey.apply(lambda r: sayilar(r["original"]) == sayilar(r["simplified"])
                        and olumsuz(r["original"]) == olumsuz(r["simplified"]), axis=1)
        print(f"{CONFIG['ESKI_YENI_DOSYA']}: sayısı ya da olumsuzluğu değişen {int((~ayni).sum())} çift atıldı, "
              f"{int(ayni.sum())} kaldı.")
        ey = ey[ayni]
    if CONFIG["ESKI_YENI_ORANI"] is not None:
        ey = ey.sample(n=min(len(ey), int(len(s_egitim) * CONFIG["ESKI_YENI_ORANI"])), random_state=CONFIG["SEED"])
    tur = "eski_yeni_sadelestir" if CONFIG["ESKI_YENI_ONEK"] == CONFIG["TASK_PREFIX"] else "eski_yeni_modernlestir"
    parcalar.append(ey.assign(prefix=CONFIG["ESKI_YENI_ONEK"], kaynak_turu=tur))
cols = ["original", "simplified", "prefix", "kaynak_turu"]
train_df = pd.concat([p[cols] for p in parcalar], ignore_index=True).sample(frac=1.0, random_state=CONFIG["SEED"]) \
    .reset_index(drop=True)
val_df = pd.concat([val_modern[cols], val_eski_yeni[cols]], ignore_index=True)
VAL_MODERN = np.flatnonzero(val_df["kaynak_turu"].eq("val_modern").to_numpy())
VAL_EY = np.flatnonzero(val_df["kaynak_turu"].eq("val_eski_yeni").to_numpy())

print("Eğitim:", train_df["kaynak_turu"].value_counts().to_dict())
print("Doğrulama:", val_df["kaynak_turu"].value_counts().to_dict())
print("Test:", test_df["test_turu"].value_counts().to_dict(), "| temiz:",
      test_df[test_df["eski_yeni_temiz"]].groupby("test_turu").size().to_dict())

# %%
# Hücre 5: Belirteçleme
from datasets import Dataset
from transformers import AutoTokenizer

# Tokenizer, E0 klasöründeki hazır tokenizer.json'dan (aynı mT5 sözlüğü). Hub'daki spiece.model'in çevrimi Colab'da
# protobuf sürüm uyumsuzluğuyla bozulabiliyor (gencode/runtime hatası -> TikToken'a düşüp çöküyor).
TOKENIZER_KAYNAK = E0_DIR if os.path.exists(f"{E0_DIR}/tokenizer.json") else CONFIG["MODEL_NAME"]
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_KAYNAK)
assert len(tokenizer) == 250100 and tokenizer.pad_token_id == 0 and tokenizer.eos_token_id == 1, "beklenmeyen tokenizer"
print("Tokenizer:", TOKENIZER_KAYNAK)

def preprocess(batch):
    enc = tokenizer([p + t for p, t in zip(batch["prefix"], batch["original"])],
                    max_length=CONFIG["MAX_INPUT_LENGTH"], truncation=True)
    enc["labels"] = tokenizer(text_target=batch["simplified"], max_length=CONFIG["MAX_TARGET_LENGTH"],
                              truncation=True)["input_ids"]
    return enc

ds_cols = ["original", "simplified", "prefix"]
train_ds = Dataset.from_pandas(train_df[ds_cols], preserve_index=False).map(preprocess, batched=True, remove_columns=ds_cols)
val_ds = Dataset.from_pandas(val_df[ds_cols], preserve_index=False).map(preprocess, batched=True, remove_columns=ds_cols)
lens = np.array([len(x) for x in train_ds["input_ids"]])
print("Girdi token uzunluğu – ortanca:", int(np.median(lens)), "| %95:", int(np.percentile(lens, 95)),
      "| kesilen:", int((lens >= CONFIG["MAX_INPUT_LENGTH"]).sum()))

# %%
# Hücre 6: Metrikler – SARI, Ateşman (src/metrics.py ile aynı), sayı koruma ve eklenen olumsuzluk (sade_filtreler)
VOWELS = set("aeıioöuüâîûAEIİOÖUÜÂÎÛ")

def tokenize_tr(text):
    return re.findall(r"\b[\wçğıöşü0-9]+\b", text.replace("İ", "i").replace("I", "ı").lower())

def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

def sari_n(src, pred, refs, n):
    k = len(refs)
    s_c, p_c = ngrams(src, n), ngrams(pred, n)
    r_c = Counter()
    for r in refs:
        r_c.update(ngrams(r, n))
    s_rep = Counter({g: v * k for g, v in s_c.items()})
    p_rep = Counter({g: v * k for g, v in p_c.items()})
    keep_sys = s_rep & p_rep; keep_good = keep_sys & r_c; keep_all = s_rep & r_c
    kp = sum(keep_good[g] / keep_sys[g] for g in keep_good) / len(keep_sys) if keep_sys else 0.0
    kr = sum(keep_good[g] / keep_all[g] for g in keep_good) / len(keep_all) if keep_all else 0.0
    kf = 2 * kp * kr / (kp + kr) if kp + kr > 0 else 0.0
    del_sys = s_rep - p_rep; del_good = del_sys - r_c
    dp = sum(del_good[g] / del_sys[g] for g in del_good) / len(del_sys) if del_sys else 0.0
    add_sys = set(p_c) - set(s_c); add_good = add_sys & set(r_c); add_all = set(r_c) - set(s_c)
    ap = len(add_good) / len(add_sys) if add_sys else 0.0
    ar = len(add_good) / len(add_all) if add_all else 0.0
    af = 2 * ap * ar / (ap + ar) if ap + ar > 0 else 0.0
    return af, kf, dp

def sari(source, prediction, reference):
    src, pred, refs = tokenize_tr(source), tokenize_tr(prediction), [tokenize_tr(reference)]
    scores = [sari_n(src, pred, refs, n) for n in range(1, 5)]
    a, k, d = (sum(x[i] for x in scores) / 4 for i in range(3))
    return (a + k + d) / 3 * 100

def corpus_sari(sources, preds, refs):
    return float(np.mean([sari(s, p, r) for s, p, r in zip(sources, preds, refs)]))

def atesman(text):
    words = re.findall(r"\b[\wçğıöşüÇĞİÖŞÜ0-9]+\b", text)
    if not words:
        return 0.0
    sentences = max(1, len(re.findall(r"[.!?]+(?:\s|$)", text)))
    syl = sum(max(1, sum(c in VOWELS for c in w)) for w in words)
    return 198.825 - 40.175 * syl / len(words) - 2.610 * len(words) / sentences

def copy_ratio(source, pred):
    s, p = set(tokenize_tr(source)), tokenize_tr(pred)
    return sum(t in s for t in p) / len(p) if p else 0.0

def sayi_orani(kaynaklar, ciktilar):
    return float(np.mean([sayilar(s) == sayilar(o) for s, o in zip(kaynaklar, ciktilar)]))

def olumsuzluk_eklenen(kaynaklar, ciktilar):
    return int(sum(olumsuz(o) > olumsuz(s) for s, o in zip(kaynaklar, ciktilar)))

def olumsuzluk_degisen(kaynaklar, ciktilar):
    # S38 (E1/E2 sonrası): yalnız ekleneni saymak, olumsuzluğu silip anlamı tersine çeviren çıktıyı ("yükümlü
    # değildir" -> "zorundadır") görmüyordu. Ekleyen ve silen çıktılar birlikte sayılır.
    return int(sum(olumsuz(o) != olumsuz(s) for s, o in zip(kaynaklar, ciktilar)))

VAL_SRC, VAL_REF = val_df["original"].tolist(), val_df["simplified"].tolist()
sec = lambda xs, idx: [xs[i] for i in idx]
# Olumsuzluk tabanı: referansların kendisinin değiştirdiği (ör. -meksizin -> -madan biçim değişimi) çıktı sayısı
OLUMSUZ_TABAN = olumsuzluk_degisen(sec(VAL_SRC, VAL_MODERN), sec(VAL_REF, VAL_MODERN))

def secim_skoru(sari_m, sayi, olz):
    return sari_m - (5.0 if sayi < CONFIG["SAYI_KORUMA_ESIGI"] else 0.0) - max(0, olz - OLUMSUZ_TABAN)

def compute_metrics(eval_preds):
    preds = eval_preds[0][0] if isinstance(eval_preds[0], tuple) else eval_preds[0]
    preds = np.where(preds < 0, tokenizer.pad_token_id, preds)
    dp = [p.strip() for p in tokenizer.batch_decode(preds, skip_special_tokens=True)]
    s_m, p_m, r_m = sec(VAL_SRC, VAL_MODERN), sec(dp, VAL_MODERN), sec(VAL_REF, VAL_MODERN)
    sari_m, sayi, olz = corpus_sari(s_m, p_m, r_m), sayi_orani(s_m, p_m), olumsuzluk_degisen(s_m, p_m)
    return {
        "secim_skoru": round(secim_skoru(sari_m, sayi, olz), 2),
        "sari_modern": round(sari_m, 2),
        "sayi_koruma": round(sayi * 100, 1),
        "olumsuz_degisen": olz,
        "olumsuz_eklenen": olumsuzluk_eklenen(s_m, p_m),
        "atesman_kazanc_modern": round(float(np.mean([atesman(p) - atesman(s) for s, p in zip(s_m, p_m)])), 1),
        "kopyalama_modern": round(float(np.mean([copy_ratio(s, p) for s, p in zip(s_m, p_m)])) * 100, 1),
        "sari_eski_yeni": round(corpus_sari(sec(VAL_SRC, VAL_EY), sec(dp, VAL_EY), sec(VAL_REF, VAL_EY)), 2),
    }

print("Kontrol – kopya taban çizgisi val_modern SARI:",
      round(corpus_sari(sec(VAL_SRC, VAL_MODERN), sec(VAL_SRC, VAL_MODERN), sec(VAL_REF, VAL_MODERN)), 2),
      "| referansın olumsuzluk sayısını değiştirdiği çıktı (taban):", OLUMSUZ_TABAN)

# %%
# Hücre 7: Model ve eğitim
import inspect
from transformers import (AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["MODEL_NAME"], dropout_rate=CONFIG["DROPOUT"])   # float32
model.gradient_checkpointing_enable()
model.config.use_cache = False                # gradient checkpointing ile uyumlu
model.generation_config.update(**URETIM_AYARLARI)   # doğrulama üretimi = test = uygulama (S6)
print(f"Parametre: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

steps_per_epoch = math.ceil(len(train_ds) / (CONFIG["BATCH_SIZE"] * CONFIG["GRAD_ACCUM"]))
total_steps = steps_per_epoch * CONFIG["NUM_EPOCHS"]
eval_steps = max(1, steps_per_epoch // 2)     # S11: yarım epoch'ta bir değerlendirme
print(f"Adım/epoch {steps_per_epoch}, toplam {total_steps}, değerlendirme her {eval_steps} adımda")

# transformers sürümleri arasında bazı argümanların adı değişti ya da kaldırıldı; yüklü sürümün kabul ettikleri
# süzülür, atlananlar ekrana yazılır.
args_kw = dict(
    output_dir=CONFIG["OUTPUT_DIR"],
    per_device_train_batch_size=CONFIG["BATCH_SIZE"],
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=CONFIG["GRAD_ACCUM"],
    learning_rate=CONFIG["LEARNING_RATE"],
    weight_decay=CONFIG["WEIGHT_DECAY"],
    optim="adafactor",
    lr_scheduler_type="linear",
    warmup_steps=max(1, int(CONFIG["WARMUP_ORANI"] * total_steps)),
    num_train_epochs=CONFIG["NUM_EPOCHS"],
    bf16=USE_BF16,
    fp16=False,
    eval_strategy="steps",
    eval_steps=eval_steps,
    save_strategy="steps",
    save_steps=eval_steps,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="secim_skoru",      # S9; val loss loglanır ama seçimde kullanılmaz
    greater_is_better=True,
    predict_with_generate=True,
    generation_max_length=URETIM_AYARLARI["max_length"],
    generation_num_beams=URETIM_AYARLARI["num_beams"],
    group_by_length=True,
    logging_steps=25,
    report_to="none",
    seed=CONFIG["SEED"],
)
gecerli = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters)
if "eval_strategy" not in gecerli and "evaluation_strategy" in gecerli:
    args_kw["evaluation_strategy"] = args_kw.pop("eval_strategy")
atlanan = [k for k in args_kw if k not in gecerli]
for k in atlanan:
    args_kw.pop(k)
if atlanan:
    print("Bu transformers sürümünde olmadığı için atlanan ayarlar:", atlanan)
args = Seq2SeqTrainingArguments(**args_kw)

trainer_kw = dict(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=CONFIG["EARLY_STOP_PATIENCE"],
                                     early_stopping_threshold=CONFIG["EARLY_STOP_ESIGI"])],
)
trainer_param = set(inspect.signature(Seq2SeqTrainer.__init__).parameters)
trainer_kw["processing_class" if "processing_class" in trainer_param else "tokenizer"] = tokenizer
trainer = Seq2SeqTrainer(**trainer_kw)

# Colab bağlantısı koparsa Hücre 1-7'yi yeniden çalıştırıp trainer.train(resume_from_checkpoint=True) deyin
trainer.train()

# %%
# Hücre 8: En iyi modeli kaydet (Streamlit arayüzünün beklediği biçimde; üretim ayarı generation_config içinde)
model = trainer.model
model.config.use_cache = True
model.generation_config.update(**URETIM_AYARLARI)
trainer.save_model(CONFIG["FINAL_DIR"])
tokenizer.save_pretrained(CONFIG["FINAL_DIR"])
gecmis = [x for x in trainer.state.log_history if "eval_secim_skoru" in x]
with open(f"{CONFIG['FINAL_DIR']}/egitim_bilgisi.json", "w", encoding="utf-8") as f:
    json.dump({"deney": DENEY, "config": CONFIG, "uretim_ayarlari": URETIM_AYARLARI,
               "best_metric_secim_skoru": trainer.state.best_metric,
               "best_checkpoint": trainer.state.best_model_checkpoint, "dogrulama_gecmisi": gecmis,
               "egitim": train_df["kaynak_turu"].value_counts().to_dict(),
               "dogrulama": val_df["kaynak_turu"].value_counts().to_dict(),
               "sentetik_sha256": sha256(f"{D}/{CONFIG['SENTETIK_DOSYA']}"), "test_insan_sha256": insan_sha},
              f, ensure_ascii=False, indent=2)
print(pd.DataFrame(gecmis).reindex(columns=["epoch", "eval_secim_skoru", "eval_sari_modern", "eval_sayi_koruma",
                                            "eval_olumsuz_degisen", "eval_sari_eski_yeni", "eval_loss"]).to_string(index=False))
print("Model kaydedildi:", CONFIG["FINAL_DIR"], os.listdir(CONFIG["FINAL_DIR"]))

# %%
# Hücre 9: Test – E0 (v3), bu deney ve varsa diğer deney aynı üretim ayarıyla (eğitim bittikten sonra bir kez)
model.eval()

def generate(mdl, texts, batch_size=16):
    outs = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer([CONFIG["TASK_PREFIX"] + t for t in texts[i:i + batch_size]], return_tensors="pt",
                          padding=True, truncation=True, max_length=CONFIG["MAX_INPUT_LENGTH"]).to(mdl.device)
        with torch.no_grad():
            gen = mdl.generate(**batch, **URETIM_AYARLARI)
        outs.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
    return [o.strip() for o in outs]

# Model cümle düzeyinde eğitildi: çok cümleli girdiler cümlelere bölünüp tek tek sadeleştirilir ve birleştirilir.
# Fıkra numarası "(2)" modele verilmez, geri eklenir. Boş ya da kaynağın %35'inden kısa çıktı DEĞİŞTİRİLMEZ, işaretlenir (S6).
_CUMLE = re.compile(r"(?<=[.!?])\s+(?=[(A-ZÇĞİÖŞÜ])")
_FIKRA = re.compile(r"^\s*(\(\d+\)|[a-zçğıöşü]\)|\d+\.)\s+")

def generate_sentencewise(mdl, texts):
    parcalar = []
    for i, t in enumerate(texts):
        for c in [c for c in _CUMLE.split(t.strip()) if c.strip()] or [t]:
            m = _FIKRA.match(c)
            parcalar.append((i, (m.group(1) + " ") if m else "", c[m.end():] if m else c))
    outs = generate(mdl, [c for _, _, c in parcalar])
    res, isaret = [[] for _ in texts], [False] * len(texts)
    for (i, onek, kaynak), o in zip(parcalar, outs):
        isaret[i] |= (not o) or len(o.split()) < 0.35 * len(kaynak.split())
        res[i].append(onek + o)
    return [" ".join(r) for r in res], isaret

src, refs = test_df["original"].tolist(), test_df["simplified"].tolist()
GRUPLAR = {
    "insan_modern": test_df["test_turu"].eq("insan_modern"),
    "altin_modern": test_df["test_turu"].eq("altin_modern"),
    "eski_yeni_tam": test_df["test_turu"].eq("eski_yeni_kanun"),
    "eski_yeni_temiz": test_df["test_turu"].eq("eski_yeni_kanun") & test_df["eski_yeni_temiz"],
}
if test_df["test_turu"].eq("insan_modern_v2").any():
    GRUPLAR["insan_modern_v2"] = test_df["test_turu"].eq("insan_modern_v2")
if test_df["test_turu"].eq("eski_yeni_kanun_v2").any():
    GRUPLAR["eski_yeni_v2_tam"] = test_df["test_turu"].eq("eski_yeni_kanun_v2")
    GRUPLAR["eski_yeni_v2_temiz"] = test_df["test_turu"].eq("eski_yeni_kanun_v2") & test_df["eski_yeni_temiz"]

from bert_score import BERTScorer
scorer = BERTScorer(model_type="dbmdz/bert-base-turkish-cased", num_layers=9, lang="tr")

def olc(ad, outs, isaret=None):
    isaret = isaret or [False] * len(outs)
    _, _, f_src = scorer.score(outs, src)
    f_src = f_src.numpy()
    satirlar = []
    for g, maske in GRUPLAR.items():
        idx = np.flatnonzero(maske.to_numpy())
        s_, o_, r_ = sec(src, idx), sec(outs, idx), sec(refs, idx)
        satirlar.append({
            "test": g, "sistem": ad, "n": len(idx),
            "SARI": round(corpus_sari(s_, o_, r_), 2),
            "Atesman_kazanc": round(float(np.mean([atesman(o) - atesman(s) for s, o in zip(s_, o_)])), 1),
            "sayi_koruma_%": round(sayi_orani(s_, o_) * 100, 1),
            "olumsuz_eklenen": olumsuzluk_eklenen(s_, o_),
            "olumsuz_degisen": olumsuzluk_degisen(s_, o_),
            "BERTScore_kaynak": round(float(f_src[idx].mean()) * 100, 1),
            "kopyalama_%": round(float(np.mean([copy_ratio(s, o) for s, o in zip(s_, o_)])) * 100, 1),
            "uzunluk_orani": round(sum(len(o.split()) for o in o_) / sum(len(s.split()) for s in s_), 2),
            "isaretli": int(sum(isaret[i] for i in idx)),
        })
    return satirlar

def tahmin_kaydet(ad, outs, isaret):
    pd.DataFrame({"test_turu": test_df["test_turu"], "eski_yeni_temiz": test_df["eski_yeni_temiz"], "original": src,
                  "reference": refs, "prediction": outs, "isaretli": isaret,
                  "sari": [round(sari(s, p, r), 1) for s, p, r in zip(src, outs, refs)]}) \
      .to_csv(f"{D}/test_tahminleri_{ad}.csv", index=False)

def kayitli_tahmin(ad):
    # Aynı URETIM_AYARLARI ile daha önce üretilmiş tahminler cümle düzeyinde okunur: {kaynak cümle: (tahmin, işaret)}.
    # Yalnız kayıtta olmayan (yeni) test cümleleri üretilir.
    yol = f"{D}/test_tahminleri_{ad}.csv"
    if not os.path.exists(yol):
        return {}
    t = pd.read_csv(yol, keep_default_na=False)
    return dict(zip(t["original"].astype(str).str.strip(),
                    zip(t["prediction"].astype(str), t["isaretli"].astype(str).eq("True"))))

rows = olc("kopya (taban)", src) + olc("referans (üst sınır)", refs)
SISTEMLER, CIKTILAR = {}, {}
for ad, yol in [("E0 (hukuki_model_v3)", E0_DIR), (f"{DENEY} (bu eğitim)", None)] + \
               [(f"{e} ({os.path.basename(y)})", y) for e, y in DIGER_DIRLER.items()]:
    if yol is not None and not os.path.isdir(yol):
        print(f"{yol} yok: {ad} ölçülmedi.")
        continue
    kayit = kayitli_tahmin(os.path.basename(yol)) if yol is not None else {}
    eksik = list(dict.fromkeys(s for s in src if s not in kayit))
    if eksik:
        mdl = model if yol is None else AutoModelForSeq2SeqLM.from_pretrained(yol).to(model.device).eval()
        o_, i_ = generate_sentencewise(mdl, eksik)
        kayit.update(zip(eksik, zip(o_, i_)))
        if yol is not None:
            del mdl
            torch.cuda.empty_cache()
    outs, isaret = [kayit[s][0] for s in src], [kayit[s][1] for s in src]
    print(f"{ad}: {len(set(src)) - len(eksik)} kayıtlı, {len(eksik)} yeni üretilen test cümlesi.")
    if eksik:
        tahmin_kaydet(os.path.basename(yol or CONFIG["FINAL_DIR"]), outs, isaret)
    rows += olc(ad, outs, isaret)
    SISTEMLER[ad.split()[0]] = ad
    CIKTILAR[ad.split()[0]] = outs

sonuc = pd.DataFrame(rows)
pd.set_option("display.width", 250)
for g in GRUPLAR:
    print(f"\n=== {g}\n" + sonuc[sonuc["test"] == g].drop(columns="test").to_string(index=False))
sonuc.to_csv(f"{CONFIG['FINAL_DIR']}/test_sonuclari.csv", index=False)

# v1 testleri: bilgi amaçlı (E1-E3 kararları bunlarla verildi; E4 kararı aşağıda v2 testleriyle).
# Kazanan kuralı (S20, S38'de E3'ten önce düzeltildi): insan testinde SARI >= E0 + 5, sayı koruma >= %98,
# olumsuzluğu değişen (eklenen + silinen) çıktı <= E0, eski_yeni temiz SARI >= 50. Birden çok deney geçerse en yüksek
# insan SARI'sına 3 puandan yakın olanlardan en basiti (E1 < E2 < E3) seçilir.
def deger(sistem, test, kolon):
    return sonuc[(sonuc["sistem"] == SISTEMLER[sistem]) & (sonuc["test"] == test)][kolon].item()

if "E0" not in SISTEMLER:
    print("\nE0 ölçülemedi: kazanan kuralı uygulanamaz.")
else:
    gecen = {}
    for e in [x for x in DENEYLER if x in SISTEMLER]:
        k = {"SARI >= E0+5": deger(e, "insan_modern", "SARI") >= deger("E0", "insan_modern", "SARI") + 5,
             "sayı koruma >= %98": deger(e, "insan_modern", "sayi_koruma_%") >= 98,
             "olumsuzluk değişimi <= E0": deger(e, "insan_modern", "olumsuz_degisen")
                                          <= deger("E0", "insan_modern", "olumsuz_degisen"),
             "eski_yeni temiz SARI >= 50": deger(e, "eski_yeni_temiz", "SARI") >= 50}
        print(f"\n{e}: " + ", ".join(f"{a} {'EVET' if b else 'HAYIR'}" for a, b in k.items()))
        if all(k.values()):
            gecen[e] = deger(e, "insan_modern", "SARI")
    if not gecen:
        print("Kazanan yok: AKTIF_MODEL değişmez.")
    else:
        en_iyi = max(gecen.values())
        kazanan = next(e for e in DENEYLER if e in gecen and en_iyi - gecen[e] < 3)
        print("Geçenler:", gecen, "-> Kazanan:", kazanan)

# E4 kuralı (S38, E4 eğitilmeden önce kayıtlı; AKTIF_MODEL şu an E3). Yalnız v2 testleri, E3'e göre:
# eski_yeni_v2 temiz SARI >= E3 + 3 (hedef), insan_v2 SARI >= E3 - 2 (modern metinde gerileme yok),
# insan_v2 sayı koruma >= %98, insan_v2 olumsuzluğu değişen <= max(E3, referans). Hepsi -> E4 aktif; yoksa E3 kalır.
if {"E3", "E4"} <= set(SISTEMLER) and {"insan_modern_v2", "eski_yeni_v2_temiz"} <= set(GRUPLAR):
    ref_olz = sonuc[(sonuc["sistem"] == "referans (üst sınır)") & (sonuc["test"] == "insan_modern_v2")]["olumsuz_degisen"].item()
    k = {"eski_yeni_v2 temiz SARI >= E3+3": deger("E4", "eski_yeni_v2_temiz", "SARI")
                                            >= deger("E3", "eski_yeni_v2_temiz", "SARI") + 3,
         "insan_v2 SARI >= E3-2": deger("E4", "insan_modern_v2", "SARI") >= deger("E3", "insan_modern_v2", "SARI") - 2,
         "insan_v2 sayı koruma >= %98": deger("E4", "insan_modern_v2", "sayi_koruma_%") >= 98,
         "insan_v2 olumsuzluk değişimi <= max(E3, referans)": deger("E4", "insan_modern_v2", "olumsuz_degisen")
                                                              <= max(deger("E3", "insan_modern_v2", "olumsuz_degisen"), ref_olz)}
    print("\nE4 kuralı (v2): " + ", ".join(f"{a} {'EVET' if b else 'HAYIR'}" for a, b in k.items()))
    print("-> E4 aktif model olur." if all(k.values()) else "-> E3 aktif kalır.")
else:
    print("\nE4 kuralı uygulanamadı (E3, E4 ya da v2 testlerinden biri eksik).")

_insan = list(np.flatnonzero(GRUPLAR.get("insan_modern_v2", GRUPLAR["insan_modern"]).to_numpy()))
for i in random.Random(1).sample(_insan, min(5, len(_insan))):
    print("\nORİJİNAL :", src[i]); print("REFERANS :", refs[i])
    for e, outs in CIKTILAR.items():
        print(f"{e:<9}:", outs[i])

# %%
# Hücre 10: Kendi metninizle deneyin
ornek = ("Kiracı, konut ve çatılı işyeri kiralarında, sözleşmede aksi öngörülmemişse, ısıtma, aydınlatma ve su gibi "
         "kullanma giderlerine katlanmakla yükümlüdür.")
print(generate_sentencewise(model, [ornek])[0][0])

# %%
# Hücre 11: Modeli zip olarak indir
# Bilgisayarınızda proje klasörünün içine açın. Arayüz modeli spec S21'deki AKTIF_MODEL ayarıyla seçer
# (yalnız kazanan kuralını geçen model).
MODEL_ADI = os.path.basename(CONFIG["FINAL_DIR"])
!cd "{CONFIG['DRIVE_DIR']}" && zip -rq {MODEL_ADI}.zip {MODEL_ADI} && ls -lh {MODEL_ADI}.zip
