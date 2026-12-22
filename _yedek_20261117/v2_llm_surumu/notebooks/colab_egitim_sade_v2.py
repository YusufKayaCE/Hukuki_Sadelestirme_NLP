# %% [markdown]
# # Hukuki Metin Sadeleştirme v2 – Gerçek Sadeleştirme Verisiyle mT5 Eğitimi (Google Colab)
#
# Bu defter, eski modelin yerine geçecek **hukuki_model_v2** modelini eğitir.
#
# **Eski modelin sorunu:** Sözlük kurallarıyla üretilmiş çiftlerle eğitilmişti (çoğu çift metni daha da
# zorlaştırıyordu) ve doğrulamada ROUGE-L 99 alması aslında metni kopyaladığını gösteriyordu.
#
# **Bu defterdeki farklar**
# - Veri: Claude ile üretilip filtrelenmiş cümle düzeyi "orijinal → sade" çiftleri (`sade_llm_egitim.csv`)
#   + elle yazılmış tohum çiftler (`sade_tohum_egitim.csv`). İsteğe bağlı olarak Yargıtay karar→özet
#   çiftleri ayrı bir görev (`özetle: ` ön eki) olarak eklenir (veri arttırımı / alan uyumu).
# - En iyi model **SARI** ile seçilir (ROUGE değil). SARI kopyalamayı cezalandırır.
# - Test, eğitime hiç girmeyen 77 çiftlik altın kümede yapılır (`test_sade_altin.csv`).
# - Erken durdurma, bf16 (destekleyen GPU'da), dinamik dolgu.
#
# **Hazırlık (bilgisayarınızda):**
# 1. `python scripts/sade_veri_hazirla.py`
# 2. `python scripts/llm_ile_sade_veri_uret.py --deneme 40` → sonuçlar iyiyse → `python scripts/llm_ile_sade_veri_uret.py`
# 3. `data/processed/` içindeki şu dosyaları Google Drive'da **MyDrive/hukuki_sadelestirme/** klasörüne yükleyin:
#    `sade_llm_egitim.csv`, `sade_tohum_egitim.csv`, `test_sade_altin.csv`
#    (isteğe bağlı: `real_training_pairs.csv` – Yargıtay özet görevi için)
#
# **Colab:** Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU (T4 yeterli; L4/A100 daha hızlı).
# Süre (≈8.000 cümle, mt5-base): T4 ≈ 1–1,5 saat, L4 ≈ 35 dk, A100 ≈ 15 dk.

# %%
# Hücre 1: GPU kontrolü
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %%
# Hücre 2: Paket kurulumu
!pip install -q "transformers>=4.46" "datasets>=2.20" "accelerate>=0.33" sentencepiece evaluate bert-score

# %%
# Hücre 3: Ayarlar ve Google Drive
import os, re, json, math, random
from collections import Counter
import numpy as np
import pandas as pd
import torch
from google.colab import drive

drive.mount("/content/drive")

CONFIG = {
    # A100/L4 varsa "google/mt5-large" daha iyi sonuç verir (BATCH_SIZE'ı 4'e, LR'yi 3e-4'e düşürün)
    "MODEL_NAME": "google/mt5-base",
    "TASK_PREFIX": "sadeleştir: ",        # Streamlit arayüzü (src/model.py) aynı ön eki kullanır
    "SUMMARY_PREFIX": "özetle: ",
    "USE_YARGITAY_SUMMARY": True,         # Yargıtay karar->özet çiftlerini ek görev olarak kat
    "MAX_SUMMARY_PAIRS": 2000,            # Özet görevi sadeleştirmeyi bastırmasın diye sınırlı
    "MAX_INPUT_LENGTH": 256,              # Cümle düzeyi; özet görevinde baş+son kırpma ile 512
    "MAX_SUMMARY_INPUT": 512,
    "MAX_TARGET_LENGTH": 256,
    "BATCH_SIZE": 8,
    "GRAD_ACCUM": 2,                      # Efektif batch = 16
    "LEARNING_RATE": 5e-4,                # Adafactor + mT5 için tipik
    "NUM_EPOCHS": 8,
    "EARLY_STOP_PATIENCE": 2,
    "VAL_FRACTION": 0.05,
    "SEED": 42,
    "DRIVE_DIR": "/content/drive/MyDrive/hukuki_sadelestirme",
}
CONFIG["OUTPUT_DIR"] = "/content/checkpoints_v2"          # Ara kontrol noktaları yerel diskte (Drive'ı doldurmaz)
CONFIG["FINAL_DIR"] = f"{CONFIG['DRIVE_DIR']}/hukuki_model_v2"
os.makedirs(CONFIG["DRIVE_DIR"], exist_ok=True)

random.seed(CONFIG["SEED"]); np.random.seed(CONFIG["SEED"]); torch.manual_seed(CONFIG["SEED"])
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "YOK")
print("bf16:", USE_BF16, "(T4'te False normaldir; mT5 fp16'da NaN verdiği için fp16 kullanılmaz)")

# %%
# Hücre 4: Veriyi yükle
D = CONFIG["DRIVE_DIR"]
def need(name):
    path = f"{D}/{name}"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} bulunamadı. Dosyayı Drive'da {D}/ klasörüne yükleyin.")
    return pd.read_csv(path)

test_df = need("test_sade_altin.csv")
parts = [need("sade_llm_egitim.csv")]
if os.path.exists(f"{D}/sade_tohum_egitim.csv"):
    tohum = pd.read_csv(f"{D}/sade_tohum_egitim.csv")
    parts += [tohum, tohum]                # En kaliteli (elle yazılmış) çiftler 2 kez görülsün
simp_df = pd.concat(parts, ignore_index=True)[["original", "simplified"]].dropna()
simp_df["original"] = simp_df["original"].str.strip()
simp_df["simplified"] = simp_df["simplified"].str.strip()

# Güvence: test cümleleri asla eğitime girmez
test_set = set(test_df["original"].str.strip())
before = len(simp_df)
simp_df = simp_df[~simp_df["original"].isin(test_set)]
print(f"Testle çakışan {before - len(simp_df)} satır çıkarıldı.")
simp_df["prefix"] = CONFIG["TASK_PREFIX"]

# Doğrulama kümesi yalnızca sadeleştirme görevinden (SARI ile model seçimi için); tekrar eden
# tohum çiftleri doğrulamaya sızmasın diye ayrım tekil cümleler üzerinden yapılır.
uniq = simp_df.drop_duplicates(subset=["original"]).sample(frac=1.0, random_state=CONFIG["SEED"])
n_val = min(max(100, int(len(uniq) * CONFIG["VAL_FRACTION"])), len(uniq) // 4)
val_df = uniq.iloc[:n_val].reset_index(drop=True)
train_df = simp_df[~simp_df["original"].isin(set(val_df["original"]))]

if CONFIG["USE_YARGITAY_SUMMARY"] and os.path.exists(f"{D}/real_training_pairs.csv"):
    ozet = pd.read_csv(f"{D}/real_training_pairs.csv")
    ozet = ozet[ozet["task"] == "ozetleyerek_sadelestirme"][["original", "simplified"]].dropna()
    ozet = ozet.sample(n=min(CONFIG["MAX_SUMMARY_PAIRS"], len(ozet)), random_state=CONFIG["SEED"])
    ozet["prefix"] = CONFIG["SUMMARY_PREFIX"]
    train_df = pd.concat([train_df, ozet], ignore_index=True)
    print(f"Yargıtay özet görevi eklendi: {len(ozet)} çift")

train_df = train_df.sample(frac=1.0, random_state=CONFIG["SEED"]).reset_index(drop=True)
print(f"Eğitim: {len(train_df)} | Doğrulama: {len(val_df)} | Altın test: {len(test_df)}")
print(train_df["prefix"].value_counts())

# %%
# Hücre 5: Belirteçleme
from datasets import Dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(CONFIG["MODEL_NAME"])

def head_tail(ids, max_len, head=128):
    """Uzun girdide baştan `head` ve sondan kalan kadar token tutar (son token EOS)."""
    if len(ids) <= max_len:
        return ids
    return ids[:head] + ids[-(max_len - head):]

def preprocess(batch):
    inputs = [p + t for p, t in zip(batch["prefix"], batch["original"])]
    enc = tokenizer(inputs, truncation=False)
    input_ids = []
    for p, ids in zip(batch["prefix"], enc["input_ids"]):
        limit = CONFIG["MAX_SUMMARY_INPUT"] if p == CONFIG["SUMMARY_PREFIX"] else CONFIG["MAX_INPUT_LENGTH"]
        input_ids.append(head_tail(ids, limit))
    labels = tokenizer(text_target=batch["simplified"], max_length=CONFIG["MAX_TARGET_LENGTH"], truncation=True)
    return {"input_ids": input_ids, "attention_mask": [[1] * len(x) for x in input_ids], "labels": labels["input_ids"]}

cols = ["original", "simplified", "prefix"]
train_ds = Dataset.from_pandas(train_df[cols], preserve_index=False).map(preprocess, batched=True, remove_columns=cols)
val_ds = Dataset.from_pandas(val_df[cols], preserve_index=False).map(preprocess, batched=True, remove_columns=cols)
lens = np.array([len(x) for x in train_ds["input_ids"]])
print("Girdi token uzunluğu – ortanca:", int(np.median(lens)), "| %95:", int(np.percentile(lens, 95)))

# %%
# Hücre 6: Metrikler – SARI (ana metrik) + Ateşman (src/metrics.py ile aynı hesap)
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

VAL_SOURCES = val_df["original"].tolist()   # compute_metrics sırayı korur

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
    preds = np.where(preds < 0, tokenizer.pad_token_id, preds)
    labels = np.where(labels < 0, tokenizer.pad_token_id, labels)
    dp = [p.strip() for p in tokenizer.batch_decode(preds, skip_special_tokens=True)]
    dl = [l.strip() for l in tokenizer.batch_decode(labels, skip_special_tokens=True)]
    return {
        "sari": round(corpus_sari(VAL_SOURCES, dp, dl), 2),
        "atesman": round(float(np.mean([atesman(p) for p in dp])), 2),
        "kopyalama": round(float(np.mean([copy_ratio(s, p) for s, p in zip(VAL_SOURCES, dp)])) * 100, 1),
    }

print("Kontrol – kopya taban çizgisi doğrulama SARI:",
      round(corpus_sari(VAL_SOURCES, VAL_SOURCES, val_df["simplified"].tolist()), 2))

# %%
# Hücre 7: Model ve eğitim
from transformers import (AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["MODEL_NAME"])   # float32 (mT5 fp16'da taşar)
model.gradient_checkpointing_enable()
print(f"Parametre: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

steps_per_epoch = math.ceil(len(train_ds) / (CONFIG["BATCH_SIZE"] * CONFIG["GRAD_ACCUM"]))
total_steps = steps_per_epoch * CONFIG["NUM_EPOCHS"]

args = Seq2SeqTrainingArguments(
    output_dir=CONFIG["OUTPUT_DIR"],
    per_device_train_batch_size=CONFIG["BATCH_SIZE"],
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=CONFIG["GRAD_ACCUM"],
    learning_rate=CONFIG["LEARNING_RATE"],
    optim="adafactor",
    lr_scheduler_type="linear",
    warmup_steps=max(1, int(0.05 * total_steps)),
    num_train_epochs=CONFIG["NUM_EPOCHS"],
    bf16=USE_BF16,
    fp16=False,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="sari",
    greater_is_better=True,
    predict_with_generate=True,
    generation_max_length=CONFIG["MAX_TARGET_LENGTH"],
    generation_num_beams=2,
    group_by_length=True,                 # Benzer uzunluktaki örnekler aynı batch'te: daha az dolgu, daha hızlı
    logging_steps=25,
    report_to="none",
    seed=CONFIG["SEED"],
)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=CONFIG["EARLY_STOP_PATIENCE"])],
)

# Colab bağlantısı koparsa aynı hücreleri çalıştırıp trainer.train(resume_from_checkpoint=True) deyin
trainer.train()

# %%
# Hücre 8: En iyi modeli kaydet (Streamlit arayüzünün beklediği biçimde)
model = trainer.model
model.generation_config.max_length = CONFIG["MAX_TARGET_LENGTH"]   # eski modeldeki max_length=20 sorununu önler
model.generation_config.num_beams = 4
model.generation_config.no_repeat_ngram_size = 3
model.generation_config.early_stopping = True
trainer.save_model(CONFIG["FINAL_DIR"])
tokenizer.save_pretrained(CONFIG["FINAL_DIR"])
with open(f"{CONFIG['FINAL_DIR']}/egitim_bilgisi.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "best_metric_sari": trainer.state.best_metric,
               "train_size": len(train_ds), "val_size": len(val_ds)}, f, ensure_ascii=False, indent=2)
print("Model kaydedildi:", CONFIG["FINAL_DIR"], os.listdir(CONFIG["FINAL_DIR"]))

# %%
# Hücre 9: Altın test kümesinde değerlendirme (eğitime hiç girmedi)
model.eval()

def generate(texts, prefix=CONFIG["TASK_PREFIX"], batch_size=16, num_beams=4):
    outs = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer([prefix + t for t in texts[i:i + batch_size]], return_tensors="pt", padding=True,
                          truncation=True, max_length=CONFIG["MAX_INPUT_LENGTH"]).to(model.device)
        max_new = min(CONFIG["MAX_TARGET_LENGTH"], int(batch["input_ids"].shape[1] * 1.5) + 16)
        with torch.no_grad():
            gen = model.generate(**batch, num_beams=num_beams, max_new_tokens=max_new,
                                 no_repeat_ngram_size=3, repetition_penalty=1.15, early_stopping=True)
        outs.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
    return [o.strip() for o in outs]

src, refs = test_df["original"].tolist(), test_df["simplified"].tolist()
preds = generate(src)

def report(name, outs):
    return {
        "sistem": name,
        "SARI": round(corpus_sari(src, outs, refs), 2),
        "Atesman": round(float(np.mean([atesman(o) for o in outs])), 1),
        "kopyalama_%": round(float(np.mean([copy_ratio(s, o) for s, o in zip(src, outs)])) * 100, 1),
        "uzunluk_orani": round(sum(len(o.split()) for o in outs) / sum(len(s.split()) for s in src), 2),
    }

rows = [report("kopya (taban çizgisi)", src), report("referans (üst sınır)", refs), report("hukuki_model_v2", preds)]

# İsteğe bağlı: eski modeli de aynı kümede ölçmek için Drive'a 'hukuki_model' klasörünü yükleyip True yapın
COMPARE_OLD = False
if COMPARE_OLD and os.path.isdir(f"{D}/hukuki_model"):
    old = AutoModelForSeq2SeqLM.from_pretrained(f"{D}/hukuki_model").to(model.device).eval()
    new_model, model = model, old
    rows.append(report("hukuki_model (eski)", generate(src)))
    model = new_model; del old

print(pd.DataFrame(rows).to_string(index=False))

from bert_score import BERTScorer
scorer = BERTScorer(model_type="dbmdz/bert-base-turkish-cased", num_layers=9, lang="tr")
_, _, f_ref = scorer.score(preds, refs)
_, _, f_src = scorer.score(preds, src)
print(f"BERTScore F1 – referansla: {f_ref.mean().item() * 100:.1f} | kaynakla (anlam korunumu): {f_src.mean().item() * 100:.1f}")

pd.DataFrame({"original": src, "reference": refs, "prediction": preds,
              "sari": [round(sari(s, p, r), 1) for s, p, r in zip(src, preds, refs)]}) \
  .to_csv(f"{D}/test_tahminleri_v2.csv", index=False)

for i in random.Random(1).sample(range(len(src)), 5):
    print("\nORİJİNAL :", src[i]); print("REFERANS :", refs[i]); print("MODEL    :", preds[i])

# %%
# Hücre 10: Kendi metninizle deneyin
ornek = ("Müstecir, akit müddetince kiralayana tediyesini taahhüt eylediği kira bedelini muacceliyet kesbettiği "
         "tarihten itibaren en geç beş iş günü zarfında ifa etmediği takdirde, kiralayan tarafından ihtara hacet "
         "kalmaksızın cari kira yılının bakiye tüm kira bedelleri muaccel hale gelecektir.")
print(generate([ornek])[0])

# %%
# Hücre 11: Modeli zip olarak indir
# Bilgisayarınızda proje klasörünün içine `hukuki_model_v2/` olarak açın. Arayüz (app.py) bu klasörü
# otomatik olarak eski modelden önce kullanır.
!cd "{CONFIG['DRIVE_DIR']}" && zip -rq hukuki_model_v2.zip hukuki_model_v2 && ls -lh hukuki_model_v2.zip
