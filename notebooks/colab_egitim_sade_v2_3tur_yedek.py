# %% [markdown]
# # Hukuki Metin Sadeleştirme v2 – Gerçek Sadeleştirme Verisiyle mT5 Eğitimi (Google Colab)
#
# Bu defter **hukuki_model_v3** modelini eğitir (3. tur). 2. tur modeli `hukuki_model_v2` Drive'da korunur ve
# Hücre 9'da aynı test kümesinde yan yana ölçülür.
#
# **3. turdaki değişiklikler (2. tur: kopyalama %85,6, altın modern SARI 20,1):**
# - Veri filtreleri: sayısı değişen çiftler (ceza/süre/madde atfı), içeriği yeniden yazılmış çiftler ve
#   neredeyse kopya çiftler eğitimden çıkarıldı; çok sadeleşen çiftler 2 kez gösteriliyor. Eğitim hedeflerinin
#   kopya oranı %60 → %55. Test kümesi 2. turla birebir aynı.
# - Eğitim 8 yerine en fazla 15 epoch (2. turda doğrulama SARI'sı 7. epochta hâlâ artıyordu), sabır 3.
# - Hücre 10: kopyalamayı sınırlayan üretim ayarı doğrulamada otomatik seçilir ve modele kaydedilir.
#
# **4. tur (isteğe bağlı):** Drive'da `sentetik_modern_sade.csv` varsa (colab_sentetik_veri_uret.ipynb),
# "modern kanun dili → sade Türkçe" çiftleri `kaynak_turu=sentetik_modern` etiketiyle eklenir ve model
# **hukuki_model_v4** olarak kaydedilir. Karşılaştırma için `SENTETIK_ORAN` = 0 yapılırsa sentetik veri kullanılmaz.
#
# **Eski modelin sorunu:** Sözlük kurallarıyla üretilmiş çiftlerle eğitilmişti (çoğu çift metni daha da
# zorlaştırıyordu) ve doğrulamada ROUGE-L 99 alması aslında metni kopyaladığını gösteriyordu.
#
# **Bu defterdeki farklar**
# - Veri tamamen internetten çekilen **gerçek, insan yazımı** metinlerdir; hiçbir hedef metin LLM ile üretilmez:
#   * Eski kanun → yeni kanun cümle çiftleri (818 Borçlar K. → 6098 TBK, 765 TCK → 5237 TCK,
#     6762 TTK → 6102 TTK, 1086 HUMK → 6100 HMK, 1412 CMUK → 5271 CMK). Yeni kanunlar yazılırken dil sadeleştirildiği için her çift gerçek bir
#     "zor → sade" örneğidir (`egitim_gercek.csv`, `dogrulama_gercek.csv`).
#   * İsteğe bağlı: Yargıtay karar → hukukçu özeti çiftleri ayrı görev olarak (`özetle: ` ön eki).
# - En iyi model **SARI** ile seçilir (ROUGE değil). SARI kopyalamayı cezalandırır.
# - Test, eğitime hiç girmeyen `test_gercek.csv` ile yapılır: ayrılmış kanun maddeleri + projenin
#   17 altın çifti (bugünkü kanun dili → sade). Sonuçlar iki tür için ayrı raporlanır.
# - Erken durdurma, bf16 (destekleyen GPU'da), dinamik dolgu.
#
# **Hazırlık (bilgisayarınızda):**
# 1. `python scripts/kanun_paralel_veri_indir.py`   (kanun metinlerini indirir ve cümleleri eşleştirir)
# 2. `python scripts/sade_veri_hazirla.py`          (madde düzeyinde eğitim/doğrulama/test bölmesi)
# 3. (isteğe bağlı) `python scripts/gercek_veri_indir.py`  (Yargıtay özetleri → `real_training_pairs.csv`)
# 4. `data/processed/` içindeki şu dosyaları Google Drive'da **MyDrive/hukuki_sadelestirme/** klasörüne yükleyin:
#    `egitim_gercek.csv`, `dogrulama_gercek.csv`, `test_gercek.csv` (isteğe bağlı: `real_training_pairs.csv`)
#
# **Colab:** Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU (T4 yeterli; L4/A100 daha hızlı).
# Süre (≈2.000 sadeleştirme + 800 özet çifti, en fazla 15 epoch, mt5-base): L4 ≈ 40–50 dk, A100 ≈ 20–25 dk.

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
    "MAX_SUMMARY_PAIRS": 800,             # Özet görevi sadeleştirmeyi (≈1.300 çift) bastırmasın diye sınırlı
    "MAX_INPUT_LENGTH": 256,              # Cümle düzeyi; özet görevinde baş+son kırpma ile 512
    "MAX_SUMMARY_INPUT": 512,
    "MAX_TARGET_LENGTH": 256,
    "BATCH_SIZE": 8,
    "GRAD_ACCUM": 2,                      # Efektif batch = 16
    "LEARNING_RATE": 5e-4,                # Adafactor + mT5 için tipik
    "NUM_EPOCHS": 15,
    "EARLY_STOP_PATIENCE": 3,
    "SEED": 42,
    # 4. tur: Colab'da açık LLM ile üretilen "modern kanun dili -> sade Türkçe" çiftleri
    # (notebooks/colab_sentetik_veri_uret.ipynb). Sentetik eğitim çifti sayısı en fazla
    # (gerçek eğitim satırı × SENTETIK_ORAN) olur. 0 = kullanma (karşılaştırma/ablation için).
    # None = sınırsız: dosyadaki tüm sentetik eğitim çiftleri girer (2026-12-13 kullanıcı kararı, spec S38).
    "SENTETIK_DOSYA": "sentetik_modern_sade.csv",
    "SENTETIK_ORAN": None,
    "DRIVE_DIR": "/content/drive/MyDrive/hukuki_sadelestirme",
}
CONFIG["OUTPUT_DIR"] = "/content/checkpoints_v2"          # Ara kontrol noktaları yerel diskte (Drive'ı doldurmaz)
SENTETIK_VAR = CONFIG["SENTETIK_ORAN"] != 0 and os.path.exists(f"{CONFIG['DRIVE_DIR']}/{CONFIG['SENTETIK_DOSYA']}")
# Sentetik veriyle eğitilen model v4, yalnız gerçek veriyle eğitilen v3 olarak kaydedilir; ikisi de korunur
CONFIG["FINAL_DIR"] = f"{CONFIG['DRIVE_DIR']}/hukuki_model_{'v4' if SENTETIK_VAR else 'v3'}"
ONCEKI_MODELLER = [f"{CONFIG['DRIVE_DIR']}/hukuki_model_{v}" for v in ("v3", "v2")
                   if f"hukuki_model_{v}" != os.path.basename(CONFIG["FINAL_DIR"])]   # kıyas için (silinmez)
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

def temiz(df):
    df = df[["original", "simplified"]].dropna().copy()
    df["original"] = df["original"].str.strip()
    df["simplified"] = df["simplified"].str.strip()
    return df

test_df = need("test_gercek.csv")
if "test_turu" not in test_df:
    test_df["test_turu"] = "hepsi"
train_df = temiz(need("egitim_gercek.csv"))
val_df = temiz(need("dogrulama_gercek.csv")).reset_index(drop=True)   # madde düzeyinde ayrılmış

# Güvence: test cümleleri asla eğitime/doğrulamaya girmez
test_set = set(test_df["original"].str.strip())
before = len(train_df)
train_df = train_df[~train_df["original"].isin(test_set)]
val_df = val_df[~val_df["original"].isin(test_set)].reset_index(drop=True)
print(f"Testle çakışan {before - len(train_df)} eğitim satırı çıkarıldı.")
train_df["prefix"] = CONFIG["TASK_PREFIX"]
val_df["prefix"] = CONFIG["TASK_PREFIX"]
train_df["kaynak_turu"] = "gercek_eski_yeni"
val_df["kaynak_turu"] = "gercek_eski_yeni"

if SENTETIK_VAR:
    sent = pd.read_csv(f"{D}/{CONFIG['SENTETIK_DOSYA']}")
    sent = sent[~sent["original"].str.strip().isin(test_set)]
    s_egitim = temiz(sent[sent["kume"] == "egitim"])
    s_dog = temiz(sent[sent["kume"] == "dogrulama"])
    if CONFIG["SENTETIK_ORAN"] is not None:
        s_egitim = s_egitim.sample(n=min(len(s_egitim), int(len(train_df) * CONFIG["SENTETIK_ORAN"])),
                                   random_state=CONFIG["SEED"])
    for x in (s_egitim, s_dog):
        x["prefix"] = CONFIG["TASK_PREFIX"]
        x["kaynak_turu"] = "sentetik_modern"
    train_df = pd.concat([train_df, s_egitim], ignore_index=True)
    val_df = pd.concat([val_df, s_dog], ignore_index=True).reset_index(drop=True)   # model seçimi modern sadeleştirmeyi de görsün
    print(f"Sentetik modern->sade: eğitim {len(s_egitim)}, doğrulama {len(s_dog)} çift ({CONFIG['SENTETIK_DOSYA']})")
else:
    print("Sentetik veri kullanılmıyor (dosya yok ya da SENTETIK_ORAN=0) -> model:", CONFIG["FINAL_DIR"])

if CONFIG["USE_YARGITAY_SUMMARY"] and os.path.exists(f"{D}/real_training_pairs.csv"):
    ozet = pd.read_csv(f"{D}/real_training_pairs.csv")
    ozet = ozet[ozet["task"] == "ozetleyerek_sadelestirme"][["original", "simplified"]].dropna()
    ozet = ozet.sample(n=min(CONFIG["MAX_SUMMARY_PAIRS"], len(ozet)), random_state=CONFIG["SEED"])
    ozet["prefix"] = CONFIG["SUMMARY_PREFIX"]
    ozet["kaynak_turu"] = "yargitay_ozet"
    train_df = pd.concat([train_df, ozet], ignore_index=True)
    print(f"Yargıtay özet görevi eklendi: {len(ozet)} çift")

train_df = train_df.sample(frac=1.0, random_state=CONFIG["SEED"]).reset_index(drop=True)
print(f"Eğitim: {len(train_df)} | Doğrulama: {len(val_df)} | Test: {len(test_df)}")
print(test_df["test_turu"].value_counts())
print(train_df["kaynak_turu"].value_counts())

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
    if preds.ndim == 3:                       # generate yerine logit geldiyse (eski/yeni sürüm farkı)
        preds = preds.argmax(-1)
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
model.config.use_cache = False                # gradient checkpointing ile uyumlu
# Doğrulamadaki üretim ayarları modelin kendi üretim ayarlarına da yazılır; böylece eğitim argümanlarında
# generation_* desteklenmese bile çıktı 20 token'da kesilmez.
model.generation_config.max_length = CONFIG["MAX_TARGET_LENGTH"]
model.generation_config.num_beams = 2
print(f"Parametre: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

steps_per_epoch = math.ceil(len(train_ds) / (CONFIG["BATCH_SIZE"] * CONFIG["GRAD_ACCUM"]))
total_steps = steps_per_epoch * CONFIG["NUM_EPOCHS"]

# transformers sürümleri arasında bazı argümanların adı değişti ya da kaldırıldı (ör. group_by_length,
# evaluation_strategy -> eval_strategy, tokenizer -> processing_class). Bu yüzden argümanlar, yüklü
# sürümün kabul ettiklerine göre süzülür; atlananlar ekrana yazılır.
import inspect
args_kw = dict(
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
    group_by_length=True,                 # Varsa: benzer uzunluktaki örnekler aynı batch'te (daha hızlı)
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
    callbacks=[EarlyStoppingCallback(early_stopping_patience=CONFIG["EARLY_STOP_PATIENCE"])],
)
trainer_param = set(inspect.signature(Seq2SeqTrainer.__init__).parameters)
trainer_kw["processing_class" if "processing_class" in trainer_param else "tokenizer"] = tokenizer
trainer = Seq2SeqTrainer(**trainer_kw)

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
# Hücre 9: Gerçek test kümesinde değerlendirme (eğitime hiç girmedi)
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

# Model cümle düzeyinde eğitildi: çok cümleli girdiler cümlelere bölünüp tek tek sadeleştirilir ve
# birleştirilir (yoksa ikinci cümle düşebiliyor). Fıkra numarası "(2)" modele verilmez, geri eklenir.
_CUMLE = re.compile(r"(?<=[.!?])\s+(?=[(A-ZÇĞİÖŞÜ])")
_FIKRA = re.compile(r"^\s*(\(\d+\)|[a-zçğıöşü]\)|\d+\.)\s+")

def generate_sentencewise(texts, **kw):
    parcalar = []
    for i, t in enumerate(texts):
        for c in [c for c in _CUMLE.split(t.strip()) if c.strip()] or [t]:
            m = _FIKRA.match(c)
            parcalar.append((i, (m.group(1) + " ") if m else "", c[m.end():] if m else c))
    outs = generate([c for _, _, c in parcalar], **kw)
    res = [[] for _ in texts]
    for (i, onek, kaynak), o in zip(parcalar, outs):
        if not o or len(o.split()) < 0.35 * len(kaynak.split()):
            o = kaynak
        res[i].append(onek + o)
    return [" ".join(r) for r in res]

src, refs = test_df["original"].tolist(), test_df["simplified"].tolist()
preds = generate_sentencewise(src)

turler = test_df["test_turu"].tolist()

def report(name, outs):
    rows = []
    gruplar = [("TÜMÜ", list(range(len(src))))] + [(t, [i for i, x in enumerate(turler) if x == t])
                                                    for t in sorted(set(turler))]
    for t, idx in gruplar:
        s_, o_, r_ = [src[i] for i in idx], [outs[i] for i in idx], [refs[i] for i in idx]
        rows.append({
            "test": t, "sistem": name,
            "SARI": round(corpus_sari(s_, o_, r_), 2),
            "Atesman": round(float(np.mean([atesman(o) for o in o_])), 1),
            "kopyalama_%": round(float(np.mean([copy_ratio(s, o) for s, o in zip(s_, o_)])) * 100, 1),
            "uzunluk_orani": round(sum(len(o.split()) for o in o_) / sum(len(s.split()) for s in s_), 2),
        })
    return rows

rows = report("kopya (taban çizgisi)", src) + report("referans (üst sınır)", refs) + report(os.path.basename(CONFIG["FINAL_DIR"]), preds)

# Önceki turların modelleri (hukuki_model_v3, hukuki_model_v2) Drive'da varsa aynı test kümesinde yan yana ölçülür
for onceki in ONCEKI_MODELLER:
    if not os.path.isdir(onceki):
        continue
    old = AutoModelForSeq2SeqLM.from_pretrained(onceki).to(model.device).eval()
    new_model, model = model, old
    rows += report(os.path.basename(onceki) + " (önceki tur)", generate_sentencewise(src))
    model = new_model; del old
    torch.cuda.empty_cache()

print(pd.DataFrame(rows).sort_values(["test"], kind="stable").to_string(index=False))

from bert_score import BERTScorer
scorer = BERTScorer(model_type="dbmdz/bert-base-turkish-cased", num_layers=9, lang="tr")
_, _, f_ref = scorer.score(preds, refs)
_, _, f_src = scorer.score(preds, src)
print(f"BERTScore F1 – referansla: {f_ref.mean().item() * 100:.1f} | kaynakla (anlam korunumu): {f_src.mean().item() * 100:.1f}")

pd.DataFrame({"test_turu": turler, "original": src, "reference": refs, "prediction": preds,
              "sari": [round(sari(s, p, r), 1) for s, p, r in zip(src, preds, refs)]}) \
  .to_csv(f"{D}/test_tahminleri_{os.path.basename(CONFIG['FINAL_DIR'])}.csv", index=False)

for i in random.Random(1).sample(range(len(src)), 5):
    print("\nORİJİNAL :", src[i]); print("REFERANS :", refs[i]); print("MODEL    :", preds[i])

# %%
# Hücre 10: Kopyalamayı sınırlayan üretim ayarı (yeniden eğitim yok; ≈5-10 dk)
# encoder_no_repeat_ngram_size=N: kaynaktaki N kelimelik (token) bir diziyi çıktıya aynen kopyalamayı yasaklar.
# Değer DOĞRULAMA kümesinde seçilir (test kümesine bakılmaz). Kaynağa olmayan bir olumsuzluk ekleyen
# (anlamı ters çevirebilecek) çıktılar sayılır; bu sayıyı artıran ayar seçilmez.
_OLUMSUZ = re.compile(r"\b\w*(?:maksızın|meksizin|mayan|meyen|maz|mez|madıkça|medikçe|değil|yok)\b", re.I)
def olumsuzluk_eklenen(kaynaklar, ciktilar):
    return sum(len(_OLUMSUZ.findall(o)) > len(_OLUMSUZ.findall(s)) for s, o in zip(kaynaklar, ciktilar))

def ayarla(n):
    model.generation_config.encoder_no_repeat_ngram_size = n or None

v_src, v_ref = val_df["original"].tolist(), val_df["simplified"].tolist()
tarama = []
for n in [0, 12, 10, 8, 6]:
    ayarla(n)
    p = generate_sentencewise(v_src)
    tarama.append({"enc_ngram": n, "SARI": round(corpus_sari(v_src, p, v_ref), 2),
                   "kopyalama_%": round(float(np.mean([copy_ratio(s, o) for s, o in zip(v_src, p)])) * 100, 1),
                   "olumsuzluk_eklenen": olumsuzluk_eklenen(v_src, p)})
    print(tarama[-1])
tarama = pd.DataFrame(tarama)
taban = tarama.iloc[0]
uygun = tarama[(tarama["olumsuzluk_eklenen"] <= taban["olumsuzluk_eklenen"] + 1) & (tarama["SARI"] >= taban["SARI"] + 0.5)]
secilen = int(uygun.loc[uygun["SARI"].idxmax(), "enc_ngram"]) if len(uygun) else 0
print("\nDoğrulama taraması:\n" + tarama.to_string(index=False))
print("Seçilen encoder_no_repeat_ngram_size:", secilen or "kapalı (hiçbir değer anlamlı kazanç vermedi)")

ayarla(secilen)
if secilen:
    preds_ayarli = generate_sentencewise(src)
    rows2 = report("kopya (taban çizgisi)", src) + report("referans (üst sınır)", refs) \
          + report(os.path.basename(CONFIG["FINAL_DIR"]), preds) + report(f"+ enc_ngram={secilen}", preds_ayarli)
    print("\n" + pd.DataFrame(rows2).sort_values(["test"], kind="stable").to_string(index=False))
    print("Olumsuzluk eklenen test çıktısı: ayarsız", olumsuzluk_eklenen(src, preds), "| ayarlı", olumsuzluk_eklenen(src, preds_ayarli))
    for i in [i for i, t in enumerate(turler) if t == "altin_modern"][:3]:
        print("\nORİJİNAL :", src[i]); print("AYARSIZ  :", preds[i]); print("AYARLI   :", preds_ayarli[i])
model.generation_config.save_pretrained(CONFIG["FINAL_DIR"])   # uygulama (app.py) bu ayarı otomatik kullanır
print("Üretim ayarı kaydedildi:", CONFIG["FINAL_DIR"])

# %%
# Hücre 11: Kendi metninizle deneyin
ornek = ("Müstecir, akit müddetince kiralayana tediyesini taahhüt eylediği kira bedelini muacceliyet kesbettiği "
         "tarihten itibaren en geç beş iş günü zarfında ifa etmediği takdirde, kiralayan tarafından ihtara hacet "
         "kalmaksızın cari kira yılının bakiye tüm kira bedelleri muaccel hale gelecektir.")
print(generate_sentencewise([ornek])[0])

# %%
# Hücre 12: Modeli zip olarak indir
# Bilgisayarınızda proje klasörünün içine açın (`hukuki_model_v4/` ya da `hukuki_model_v3/`).
# Arayüz (app.py) sırayla v4, v3, v2 klasörlerini arar.
MODEL_ADI = os.path.basename(CONFIG["FINAL_DIR"])
!cd "{CONFIG['DRIVE_DIR']}" && zip -rq {MODEL_ADI}.zip {MODEL_ADI} && ls -lh {MODEL_ADI}.zip
