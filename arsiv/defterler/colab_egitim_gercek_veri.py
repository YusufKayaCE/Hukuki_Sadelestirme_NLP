# %% [markdown]
# # Hukuki Metin Sadeleştirme – Gerçek Veriyle mT5 Eğitimi (Google Colab)
#
# Bu defter **yalnızca insan yazımı** çiftlerle eğitim yapar (kural tabanlı / sentetik hedef yok):
# - **Yargıtay karar özetleri** (~5.4K): kararın tam metni → hukukçuların yazdığı ÖZET
# - **17 altın standart kanun maddesi** (yalnızca yerel CSV yüklenirse; eğitime girmez, test için ayrılır)
#
# **Çalıştırmadan önce:** `Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU` (T4 yeterli; A100/L4 daha hızlı).
#
# **Süre (yaklaşık):** T4 ≈ 2–2,5 saat, L4 ≈ 1 saat, A100 ≈ 30 dk (4 epoch).
#
# Hücreleri sırayla çalıştırın. Eğitim bitince model Drive'a kaydedilir; o klasörü
# bilgisayarınızdaki proje içindeki `hukuki_model/` klasörüne kopyalayınca Streamlit arayüzü onu kullanır.

# %%
# Hücre 1: GPU kontrolü
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %%
# Hücre 2: Paket kurulumu
!pip install -q "transformers>=4.46" "datasets>=2.20" "accelerate>=0.33" sentencepiece evaluate rouge-score sacrebleu bert-score

# %%
# Hücre 3: Ayarlar ve Google Drive
import os, re, json, math, random, urllib.request
import numpy as np
import pandas as pd
import torch
from google.colab import drive

drive.mount("/content/drive")

CONFIG = {
    "MODEL_NAME": "google/mt5-base",
    "TASK_PREFIX": "sadeleştir: ",       # Streamlit arayüzü (src/model.py) aynı ön eki kullanır
    "MAX_INPUT_LENGTH": 1024,            # T4'te bellek yetmezse 768 yapın
    "HEAD_TOKENS": 256,                  # Uzun kararlarda baştan tutulacak token (kalanı sondan alınır)
    "MAX_TARGET_LENGTH": 256,
    "BATCH_SIZE": 2,
    "GRAD_ACCUM": 8,                     # Efektif batch = 2 x 8 = 16
    "LEARNING_RATE": 5e-4,               # Adafactor ile mT5 için tipik değer
    "NUM_EPOCHS": 4,
    "VAL_SIZE": 300,
    "TEST_SIZE": 300,
    "SEED": 42,
    "DRIVE_DIR": "/content/drive/MyDrive/hukuki_sadelestirme",
}
CONFIG["CSV_PATH"] = f"{CONFIG['DRIVE_DIR']}/real_training_pairs.csv"
CONFIG["OUTPUT_DIR"] = f"{CONFIG['DRIVE_DIR']}/checkpoints"
CONFIG["FINAL_DIR"] = f"{CONFIG['DRIVE_DIR']}/hukuki_model"
os.makedirs(CONFIG["DRIVE_DIR"], exist_ok=True)

random.seed(CONFIG["SEED"]); np.random.seed(CONFIG["SEED"]); torch.manual_seed(CONFIG["SEED"])

USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "YOK")
print("bf16:", USE_BF16, "(T4'te False olması normal; mT5 fp16 ile NaN verdiği için fp16 kullanılmaz)")

# %%
# Hücre 4: Veriyi yükle
# 1. Tercih: Bilgisayarda `python scripts/gercek_veri_indir.py` ile üretilen CSV'yi
#    Drive'da MyDrive/hukuki_sadelestirme/ klasörüne yükleyin (altın standart çiftleri de içerir).
# 2. CSV yoksa Yargıtay özetleri doğrudan HuggingFace'ten indirilip aynı temizlikten geçirilir.

YARGITAY_URL = "https://huggingface.co/datasets/altaidevorg/turkish-yargitay-ruling-summarizations/resolve/main/yargitay_data.jsonl"
LOWER = "a-zçğıöşüâîû"

def clean_ocr_text(text):
    text = text.replace(" ", " ")
    text = re.sub(rf"(?<=[{LOWER}]),-\s*(?=[{LOWER}])", "", text)
    text = re.sub(rf"(?<=[{LOWER}]),(?=[{LOWER}])", "", text)
    text = re.sub(rf"\b([{LOWER}])\.(?=[{LOWER}]{{3,}})", r"\1", text)
    text = re.sub(rf"(?<=[{LOWER}])([.;])(?=[A-ZÇĞİÖŞÜ])", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()

def clean_summary(s):
    s = re.sub(r"^\s*ÖZET\s*:\s*", "", s, flags=re.IGNORECASE)
    s = clean_ocr_text(s)
    return re.sub(r"\s*\([^()]*\b(?:m\.?|md\.?|madde)\s*\d[^()]*\)\s*\.?$", "", s, flags=re.IGNORECASE).strip()

def build_from_hf():
    path = "/content/yargitay_data.jsonl"
    if not os.path.exists(path):
        urllib.request.urlretrieve(YARGITAY_URL, path)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            src = clean_ocr_text(re.sub(r"^\s*YARGITAY KARARI\s*", "", r.get("full_text") or ""))
            tgt = clean_summary(r.get("summary") or "")
            if len(src.split()) < 30 or len(tgt.split()) < 5 or len(tgt.split()) >= len(src.split()):
                continue
            rows.append({"original": src, "simplified": tgt, "task": "ozetleyerek_sadelestirme"})
    return pd.DataFrame(rows).drop_duplicates(subset=["original"])

if os.path.exists(CONFIG["CSV_PATH"]):
    df = pd.read_csv(CONFIG["CSV_PATH"])
    print("Drive'daki CSV kullanılıyor:", CONFIG["CSV_PATH"])
else:
    df = build_from_hf()
    print("CSV bulunamadı, Yargıtay özetleri HuggingFace'ten indirildi.")

df = df.dropna(subset=["original", "simplified"])
if "pair_type" in df.columns:
    df = df[df["pair_type"] == "insan_yazimi"]   # Güvence: kural tabanlı çift girmesin
print(df["task"].value_counts())

# %%
# Hücre 5: Eğitim / doğrulama / test ayrımı
# Altın standart kanun cümleleri eğitime GİRMEZ: modelin hiç görmediği cümle düzeyi testi olarak ayrılır.
gold_df = df[df["task"] == "cumle_sadelestirme"].reset_index(drop=True)
main_df = df[df["task"] != "cumle_sadelestirme"].sample(frac=1.0, random_state=CONFIG["SEED"]).reset_index(drop=True)

test_df = main_df.iloc[:CONFIG["TEST_SIZE"]]
val_df = main_df.iloc[CONFIG["TEST_SIZE"]:CONFIG["TEST_SIZE"] + CONFIG["VAL_SIZE"]]
train_df = main_df.iloc[CONFIG["TEST_SIZE"] + CONFIG["VAL_SIZE"]:]

# Test kümesini Drive'a yaz: sonradan yerelde src/metrics.py ile değerlendirmek için
test_df.to_csv(f"{CONFIG['DRIVE_DIR']}/test_pairs.csv", index=False)
print(f"Eğitim: {len(train_df)} | Doğrulama: {len(val_df)} | Test: {len(test_df)} | Altın test: {len(gold_df)}")

# %%
# Hücre 6: Belirteçleme (baş + son kırpma)
# Kararların %38'i 1024 tokendan uzun. Sadece baştan kırpmak, gerekçenin ve hükmün yer aldığı
# son kısmı atar; bu yüzden ilk HEAD_TOKENS token + son (MAX - HEAD) token tutulur.
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(CONFIG["MODEL_NAME"])
MAX_IN, HEAD = CONFIG["MAX_INPUT_LENGTH"], CONFIG["HEAD_TOKENS"]

def head_tail(ids):
    if len(ids) <= MAX_IN:
        return ids
    return ids[:HEAD] + ids[-(MAX_IN - HEAD):]   # son token EOS olduğu için korunur

def preprocess(batch):
    enc = tokenizer([CONFIG["TASK_PREFIX"] + t for t in batch["original"]], truncation=False)
    input_ids = [head_tail(ids) for ids in enc["input_ids"]]
    labels = tokenizer(text_target=batch["simplified"], max_length=CONFIG["MAX_TARGET_LENGTH"], truncation=True)
    return {
        "input_ids": input_ids,
        "attention_mask": [[1] * len(ids) for ids in input_ids],
        "labels": labels["input_ids"],
    }

cols = ["original", "simplified"]
raw = DatasetDict({
    "train": Dataset.from_pandas(train_df[cols], preserve_index=False),
    "validation": Dataset.from_pandas(val_df[cols], preserve_index=False),
})
tokenized = raw.map(preprocess, batched=True, remove_columns=cols)
lens = np.array([len(x) for x in tokenized["train"]["input_ids"]])
print("Girdi token uzunluğu – ortanca:", int(np.median(lens)), "| en fazla:", lens.max())

# %%
# Hücre 7: Model
from transformers import AutoModelForSeq2SeqLM

# Tam ince ayar (LoRA yerine): yalnızca q,v'ye LoRA uygulamak mT5'te yeni bir görevi öğretmek için zayıf kalıyor.
# Ağırlıklar varsayılan olarak float32 yüklenir (mT5 fp16'da taşma yapar).
model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["MODEL_NAME"])
model.gradient_checkpointing_enable()     # 1024 token girdiyi T4 belleğine sığdırır (eğitimde önbellek otomatik kapanır)
print(f"Parametre: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

# %%
# Hücre 8: Metrikler (Türkçe uyumlu ROUGE + Ateşman okunabilirliği)
import evaluate

rouge = evaluate.load("rouge")
VOWELS = set("aeıioöuüâîûAEIİOÖUÜÂÎÛ")

def atesman(text):
    words = re.findall(r"\w+", text)
    if not words:
        return 0.0
    sentences = max(1, len(re.findall(r"[.!?]+(?:\s|$)", text)))
    syllables = sum(max(1, sum(c in VOWELS for c in w)) for w in words)
    return 198.825 - 40.175 * syllables / len(words) - 2.610 * len(words) / sentences

def turkish_tokenize(text):
    # rouge_score'un varsayılan belirteçleyicisi ç,ğ,ı,ö,ş,ü harflerini siler
    return text.replace("İ", "i").replace("I", "ı").lower().split()

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
    preds = np.where(preds < 0, tokenizer.pad_token_id, preds)
    labels = np.where(labels < 0, tokenizer.pad_token_id, labels)
    dp = [p.strip() for p in tokenizer.batch_decode(preds, skip_special_tokens=True)]
    dl = [l.strip() for l in tokenizer.batch_decode(labels, skip_special_tokens=True)]
    res = rouge.compute(predictions=dp, references=dl, tokenizer=turkish_tokenize, use_stemmer=False)
    res = {k: round(v * 100, 2) for k, v in res.items()}
    res["atesman_tahmin"] = round(float(np.mean([atesman(p) for p in dp])), 2)
    res["ort_kelime"] = round(float(np.mean([len(p.split()) for p in dp])), 1)
    return res

# %%
# Hücre 9: Eğitim
from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

# warmup_ratio transformers 5'te kaldırıldı; adım sayısı her sürümde çalışır
total_steps = math.ceil(len(tokenized["train"]) / (CONFIG["BATCH_SIZE"] * CONFIG["GRAD_ACCUM"])) * CONFIG["NUM_EPOCHS"]

args = Seq2SeqTrainingArguments(
    output_dir=CONFIG["OUTPUT_DIR"],
    per_device_train_batch_size=CONFIG["BATCH_SIZE"],
    per_device_eval_batch_size=4,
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
    save_total_limit=1,                # Adafactor durumu küçüktür; eski AdamW'deki 4.6 GB optimizer.pt oluşmaz
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    greater_is_better=True,
    predict_with_generate=True,
    generation_max_length=CONFIG["MAX_TARGET_LENGTH"],
    generation_num_beams=2,            # Doğrulamayı hızlandırmak için; testte 4 kullanılır
    logging_steps=25,
    report_to="none",
    seed=CONFIG["SEED"],
)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

# Colab bağlantısı koparsa: aynı hücreleri çalıştırıp trainer.train(resume_from_checkpoint=True) deyin
trainer.train()

# %%
# Hücre 10: Son modeli kaydet (Streamlit arayüzünün beklediği biçimde)
trainer.save_model(CONFIG["FINAL_DIR"])
tokenizer.save_pretrained(CONFIG["FINAL_DIR"])
print("Model kaydedildi:", CONFIG["FINAL_DIR"])
print(os.listdir(CONFIG["FINAL_DIR"]))

# %%
# Hücre 11: Test kümesinde değerlendirme (beam=4)
import sacrebleu
from bert_score import BERTScorer

model.eval()

def generate(texts, batch_size=8, num_beams=4):
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = [head_tail(tokenizer(CONFIG["TASK_PREFIX"] + t)["input_ids"]) for t in texts[i:i + batch_size]]
        batch = tokenizer.pad({"input_ids": enc}, return_tensors="pt").to(model.device)
        with torch.no_grad():
            # Encoder-decoder modelde max_length yalnızca çıktıyı sınırlar; max_new_tokens ile birlikte
            # verilince generation_config'teki varsayılan max_length=20 yüzünden her batch'te uyarı basılıyordu
            gen = model.generate(**batch, num_beams=num_beams, max_length=CONFIG["MAX_TARGET_LENGTH"],
                                 no_repeat_ngram_size=3, early_stopping=True)
        outs.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
    return [o.strip() for o in outs]

preds = generate(test_df["original"].tolist())
refs = test_df["simplified"].tolist()

r = rouge.compute(predictions=preds, references=refs, tokenizer=turkish_tokenize, use_stemmer=False)
bleu = sacrebleu.corpus_bleu(preds, [refs])
scorer = BERTScorer(model_type="dbmdz/bert-base-turkish-cased", num_layers=9, lang="tr")
_, _, bf1 = scorer.score(preds, refs)

print("=" * 60)
print(f"ROUGE-1 {r['rouge1']*100:.2f} | ROUGE-2 {r['rouge2']*100:.2f} | ROUGE-L {r['rougeL']*100:.2f}")
print(f"BLEU {bleu.score:.2f} | BERTScore F1 {bf1.mean().item()*100:.2f}")
print(f"Ateşman: kaynak {np.mean([atesman(t) for t in test_df['original']]):.1f} -> "
      f"model {np.mean([atesman(p) for p in preds]):.1f} (referans {np.mean([atesman(t) for t in refs]):.1f})")
print("=" * 60)

pd.DataFrame({"original": test_df["original"], "reference": refs, "prediction": preds}) \
  .to_csv(f"{CONFIG['DRIVE_DIR']}/test_predictions.csv", index=False)

for i in range(min(3, len(preds))):
    print("\nREFERANS:", refs[i]); print("MODEL   :", preds[i])

# %%
# Hücre 12: Hiç görülmemiş kanun cümleleri (altın standart) ve kendi metniniz
if len(gold_df):
    gold_preds = generate(gold_df["original"].tolist())
    for o, ref, p in list(zip(gold_df["original"], gold_df["simplified"], gold_preds))[:5]:
        print("\nORİJİNAL:", o); print("İNSAN   :", ref); print("MODEL   :", p)

ornek = ("Müstecir, akit müddetince kiralayana tediyesini taahhüt eylediği kira bedelini muacceliyet kesbettiği "
         "tarihten itibaren en geç beş iş günü zarfında ifa etmediği takdirde, kiralayan tarafından ihtara hacet "
         "kalmaksızın cari kira yılının bakiye tüm kira bedelleri muaccel hale gelecektir.")
print("\nÖRNEK:", generate([ornek])[0])

# %%
# Hücre 13: (İsteğe bağlı) Modeli zip olarak indir
# Drive'dan klasörü indirmek yerine tek dosya isterseniz:
!cd "{CONFIG['DRIVE_DIR']}" && zip -rq hukuki_model.zip hukuki_model && ls -lh hukuki_model.zip
# Ardından Drive'dan hukuki_model.zip'i indirip proje klasöründeki hukuki_model/ içine açın.
