# %% [markdown]
# # Türkçe Hukuki Metin Sadeleştirme - Model Eğitimi (Google Colab)
#
# Bu çalışma defteri, karmaşık, arkaik ve anlaşılması güç Türkçe hukuki metinleri
# (Türk Borçlar Kanunu, Türk Ceza Kanunu, Türk Medeni Kanunu maddeleri vb.)
# vatandaşların ve hukuk dışı uzmanların anlayabileceği yalın Türkçeye dönüştürmek amacıyla
# **google/mt5-base** (Multilingual T5) modelinin ince ayar (fine-tuning) ve LoRA
# (Low-Rank Adaptation - PEFT) yöntemleriyle eğitilmesini sağlar.
#
# ### İş Akışı:
# 1. **Gerekli Paketlerin Kurulumu**: Transformers, PEFT, Datasets, Değerlendirme metrikleri.
# 2. **Yapılandırma & Donanım Tespiti**: GPU hızlandırıcı kontrolü ve eğitim hiperparametreleri.
# 3. **Google Drive Bağlantısı**: Veri setini okuma ve eğitilen ağırlıkları kalıcı olarak kaydetme.
# 4. **Gerçek Hukuki Veri Seti Hazırlığı**: TBK, TMK, TCK ve TTK kanun maddelerinden 20 gerçek veri çifti ve veri ön işleme.
# 5. **Model ve Belirteçleyici Kurulumu**: Tam ince ayar (Full Fine-Tuning) ve LoRA yapılandırması.
# 6. **Eğitim Parametreleri (Seq2SeqTrainingArguments)**: Kararlı ve optimize edilmiş eğitim argümanları.
# 7. **Eğitim & Değerlendirme**: Seq2SeqTrainer ve ROUGE metrik hesaplaması ile model eğitimi.
# 8. **Test & Çıkarım (Inference)**: Örnek hukuki metinler üzerinde ROUGE, BLEU, BERTScore ve Ateşman Okunabilirlik İndeksi analizi.
# 9. **Model Dışa Aktarma (Export)**: Modelin Google Drive'a kaydedilmesi ve yerel kullanıma hazırlanması.

# %%
# Hücre 2: Gerekli Paketlerin Kurulumu
# Not: Colab ortamında bu hücreyi çalıştırarak gerekli kütüphaneleri yükleyin.
!pip install -q transformers datasets sentencepiece accelerate peft bitsandbytes rouge-score bert-score sacrebleu evaluate

# %%
# Hücre 3: İçe Aktarmalar ve Yapılandırma (Configuration)
import os
import sys
import gc
import re
import json
import math
import shutil
import logging
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    set_seed,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
)
import evaluate

# Loglama ayarları
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Rastgelelik tohumu (Tekrarlanabilirlik için)
SEED = 42
set_seed(SEED)

# Yapılandırma Sözlüğü
CONFIG: Dict[str, Any] = {
    "MODEL_NAME": "google/mt5-base",           # Türkçe desteği güçlü seq2seq temel model
    "BATCH_SIZE": 8,                           # Parti boyutu (Colab T4 GPU için optimize)
    "LEARNING_RATE": 3e-4,                     # Öğrenme hızı (AdamW)
    "NUM_EPOCHS": 10,                          # Eğitim devir sayısı
    "MAX_INPUT_LENGTH": 512,                   # Maksimum girdi belirteç uzunluğu
    "MAX_TARGET_LENGTH": 256,                  # Maksimum hedef belirteç uzunluğu
    "WARMUP_STEPS": 500,                       # Isınma adım sayısı
    "OUTPUT_DIR": "/content/drive/MyDrive/hukuki_model",  # Çıktı ve ağırlık kayıt dizini
    "TASK_PREFIX": "sadeleştir: ",             # T5 mimarisi için görev ön eki
    "USE_LORA": True,                          # GPU belleği tasarrufu için LoRA kullanımı (Önerilen)
    "LORA_R": 16,                              # LoRA rank derecesi
    "LORA_ALPHA": 32,                          # LoRA ölçekleme katsayısı
    "LORA_DROPOUT": 0.05,                      # LoRA dropout oranı
    "TARGET_MODULES": ["q", "v"],              # mT5 dikkat katmanlarında hedeflenecek modüller
    "SEED": 42,                                # Rastgelelik tohumu
}

# Donanım Kontrolü
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan Hesaplama Aygıtı: {device}")
if torch.cuda.is_available():
    print(f"GPU Modeli: {torch.cuda.get_device_name(0)}")
    print(f"Toplam GPU Belleği: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("UYARI: GPU algılanamadı. Eğitim CPU üzerinde yavaş çalışabilir. (Colab menüsünden T4 GPU seçebilirsiniz).")

# %%
# Hücre 4: Google Drive Bağlantısı (Ağırlıkların Kalıcı Kaydı İçin)
try:
    from google.colab import drive
    drive.mount("/content/drive")
    print("✓ Google Drive başarıyla bağlandı.")
except (ImportError, Exception) as drive_err:
    print(f"! Google Colab ortamında değilsiniz veya Drive bağlanamadı: {drive_err}")
    # Yerel ortamda çalışılıyorsa yerel klasör kullan
    CONFIG["OUTPUT_DIR"] = "./hukuki_model_yerel"
    os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)
    print(f"Çıktı dizini yerel olarak ayarlandı: {CONFIG['OUTPUT_DIR']}")

# %%
# Hücre 5: Veri Seti Hazırlığı
# Bu hücrede gerçek kanun maddelerinden oluşan 20 adet doğrulanmış eğitim çifti tanımlanır
# ve harici CSV/JSON yükleme desteği sunulur.

# 20 Gerçek Türkçe Hukuki Metin ve Doğru Sadeleştirmeleri
REAL_LEGAL_PAIRS: List[Dict[str, str]] = [
    {
        "original": "Sözleşme, tarafların iradelerini karşılıklı ve birbirine uygun olarak açıklamalarıyla kurulur.",
        "simplified": "Bir sözleşme, tarafların aynı konuda karşılıklı ve birbiriyle uyuşan isteklerini belirtmeleriyle geçerli hale gelir.",
        "source": "Türk Borçlar Kanunu (TBK) Madde 1",
    },
    {
        "original": "Kusurlu ve hukuka aykırı bir fiille başkasına zarar veren, bu zararı gidermekle yükümlüdür.",
        "simplified": "Kusurlu ve yasalara aykırı bir davranışla bir başkasına zarar veren kişi, meydana gelen bu zararı ödemek zorundadır.",
        "source": "Türk Borçlar Kanunu (TBK) Madde 49",
    },
    {
        "original": "Haksız fiilden doğan borç ilişkisine, haksız fiilin gerçekleştiği yer hukuku uygulanır.",
        "simplified": "Hukuka aykırı bir davranıştan doğan borçlara, bu davranışın yapıldığı yerdeki kurallar uygulanır.",
        "source": "MÖHUK Madde 34 / Genel Hukuk İlkesi",
    },
    {
        "original": "Herkes, haklarını kullanırken ve borçlarını yerine getirirken dürüstlük kurallarına uymakla yükümlüdür. Bir hakkın açıkça kötüye kullanılmasını hukuk düzeni korumaz.",
        "simplified": "Herkes haklarından yararlanırken ve borçlarını öderken dürüst davranmak zorundadır. Bir hakkın kötü niyetle kullanılmasını yasalar korumaz.",
        "source": "Türk Medeni Kanunu (TMK) Madde 2",
    },
    {
        "original": "Kanunda aksine bir hüküm bulunmadıkça, taraflardan her biri, hakkını dayandırdığı olguların varlığını ispatla yükümlüdür.",
        "simplified": "Kanunda özel bir kural yoksa, bir hak iddia eden her kişi bu iddiasını kanıtlamakla yükümlüdür.",
        "source": "Türk Medeni Kanunu (TMK) Madde 6",
    },
    {
        "original": "Kanunun açıkça suç saymadığı bir fiil için kimseye ceza verilemez ve güvenlik tedbiri uygulanamaz.",
        "simplified": "Kanunda açık bir biçimde suç olarak yazılmamış bir eylemden ötürü kimseye ceza verilemez ve tedbir uygulanamaz.",
        "source": "Türk Ceza Kanunu (TCK) Madde 2",
    },
    {
        "original": "Ceza sorumluluğu şahsidir. Kimse başkasının fiilinden dolayı sorumlu tutulamaz.",
        "simplified": "Cezai sorumluluk kişiye özeldir. Hiç kimse bir başkasının işlediği suçtan dolayı cezalandırılamaz.",
        "source": "Türk Ceza Kanunu (TCK) Madde 20",
    },
    {
        "original": "Borç hiç veya gereği gibi ifa edilmezse borçlu, kendisine hiçbir kusurun yüklenemeyeceğini ispat etmedikçe, alacaklının bundan doğan zararını gidermekle yükümlüdür.",
        "simplified": "Borç hiç ödenmez veya eksik yerine getirilirse, borçlu kusursuz olduğunu kanıtlamadıkça alacaklının uğradığı zararı karşılamak zorundadır.",
        "source": "Türk Borçlar Kanunu (TBK) Madde 112",
    },
    {
        "original": "Muaccel bir borcun borçlusu, alacaklının ihtarıyla temerrüde düşer.",
        "simplified": "Ödeme zamanı gelmiş bir borcu bulunan kişi, alacaklının resmi uyarısı üzerine gecikmiş sayılır.",
        "source": "Türk Borçlar Kanunu (TBK) Madde 117",
    },
    {
        "original": "Borcun ifası borçlunun sorumlu tutulamayacağı sebeplerle imkânsızlaşırsa, borç sona erer.",
        "simplified": "Borcun yerine getirilmesi borçlunun elinde olmayan nedenlerle tamamen imkânsız hale gelirse borç ortadan kalkar.",
        "source": "Türk Borçlar Kanunu (TBK) Madde 136",
    },
    {
        "original": "Kişilik, çocuğun sağ olarak tamamıyla doğduğu anda başlar ve ölümle sona erer.",
        "simplified": "Bireyin hukuki varlığı çocuğun sağ olarak dünyaya gelmesiyle başlar ve ölümüyle sona erer.",
        "source": "Türk Medeni Kanunu (TMK) Madde 28",
    },
    {
        "original": "Evlilik birliği, ortak hayatı sürdürmeleri kendilerinden beklenmeyecek derecede temelinden sarsılmış olursa, eşlerden her biri boşanma davası açabilir.",
        "simplified": "Eşlerin birlikte yaşaması artık beklenemeyecek kadar aralarındaki evlilik bağı bozulmuşsa, taraflardan her biri boşanmak için mahkemeye başvurabilir.",
        "source": "Türk Medeni Kanunu (TMK) Madde 166",
    },
    {
        "original": "Sözleşme kurulurken esaslı yanılmaya düşen taraf, sözleşme ile bağlı olmaz.",
        "simplified": "Sözleşme yapılırken önemli bir konuda hataya düşen taraf, sözleşmedeki şartlara uymak zorunda değildir.",
        "source": "Türk Borçlar Kanunu (TBK) Madde 32",
    },
    {
        "original": "Taraflardan biri, diğerinin aldatması sonucu bir sözleşme yapmışsa, yanılması esaslı olmasa bile, sözleşmeyle bağlı değildir.",
        "simplified": "Taraflardan biri karşı tarafın hilesi yüzünden sözleşme yapmışsa, hatası önemsiz olsa bile sözleşmeyle bağlı sayılmaz.",
        "source": "Türk Borçlar Kanunu (TBK) Madde 36",
    },
    {
        "original": "Gerek kendisine ve gerek başkasına ait bir hakka yönelmiş, gerçekleşen, gerçekleşmesi veya tekrarı muhakkak olan haksız bir saldırıyı orantılı biçimde defetmek zorunluluğu ile işlenen fiillerden dolayı faile ceza verilmez.",
        "simplified": "Kendisine ya da bir başkasına yönelik haksız bir saldırıyı durdurmak amacıyla ölçülü şekilde karşı koyan kişiye ceza verilmez.",
        "source": "Türk Ceza Kanunu (TCK) Madde 25",
    },
    {
        "original": "Suçun oluşması kastın varlığına bağlıdır. Kast, suçun kanuni tanımındaki unsurların bilerek ve istenerek gerçekleştirilmesidir.",
        "simplified": "Bir eylemin suç sayılması için kasıtlı yapılması gerekir. Kasıt, suç tanımındaki eylemin bilerek ve istenerek işlenmesidir.",
        "source": "Türk Ceza Kanunu (TCK) Madde 21",
    },
    {
        "original": "Taksirle işlenen fiiller, kanunun açıkça belirttiği hallerde cezalandırılır. Taksir, dikkat ve özen yükümlülüğüne aykırılık dolayısıyla bir neticenin öngörülmeyerek gerçekleştirilmesidir.",
        "simplified": "Dikkatsizlik ve özensizlik sonucu istemeden işlenen eylemler, yalnızca kanunda açıkça yazılmışsa cezalandırılır.",
        "source": "Türk Ceza Kanunu (TCK) Madde 22",
    },
    {
        "original": "Birden çok borçludan her biri, alacaklıya karşı borcun tamamından sorumlu olmayı kabul ettiğini bildirirse, müteselsil borçluluk doğar.",
        "simplified": "Birden fazla borçludan her biri borcun tamamını ödemeyi kabul ederse, borçluların tamamı borçtan birlikte sorumlu olur.",
        "source": "Türk Borçlar Kanunu (TBK) Madde 162",
    },
    {
        "original": "Bir şeye malik olan kimse, hukuk düzeninin sınırları içinde, o şey üzerinde dilediği gibi kullanma, yararlanma ve tasarrufta bulunma yetkisine sahiptir.",
        "simplified": "Bir malın sahibi olan kişi, yasaların sınırları içinde o malı dilediği gibi kullanabilir, gelirinden faydalanabilir veya başkasına devredebilir.",
        "source": "Türk Medeni Kanunu (TMK) Madde 683",
    },
    {
        "original": "Her tacirin, ticaretine ait bütün faaliyetlerinde basiretli bir iş adamı gibi hareket etmesi gerekir.",
        "simplified": "Ticaretle uğraşan her işletmecinin, tüm ticari işlerinde tedbirli, öngörülü ve dikkatli bir iş insanı gibi davranması zorunludur.",
        "source": "Türk Ticaret Kanunu (TTK) Madde 18",
    },
]

# Otomatik Veri Seti Arama (Drive, yerel, Colab root veya /content/)
CANDIDATE_PATHS = [
    # scripts/gercek_veri_indir.py çıktısı: yalnızca insan yazımı (gerçek) çiftler
    "/content/drive/MyDrive/real_training_pairs.csv",
    "/content/real_training_pairs.csv",
    "data/processed/real_training_pairs.csv",
    "/training_pairs.csv",
    "training_pairs.csv",
    "/content/training_pairs.csv",
    "/content/drive/MyDrive/training_pairs.csv",
    "/content/drive/MyDrive/hukuki_veri_seti.csv",
    "data/raw/training_pairs.csv",
]
found_path = None
for path in CANDIDATE_PATHS:
    if os.path.exists(path):
        found_path = path
        break

if found_path:
    print(f"✓ Harici veri seti bulundu ve yükleniyor: {found_path}")
    df_raw = pd.read_csv(found_path)
    # Temizlik: original == simplified olan veya boş olanları filtrele
    df_raw = df_raw.dropna(subset=["original", "simplified"])
    df_raw = df_raw[df_raw["original"].str.strip() != df_raw["simplified"].str.strip()]
    print(f"✓ Filtrelenmiş nitelikli eğitim çifti sayısı: {len(df_raw)}")
    raw_dataset = Dataset.from_pandas(df_raw[["original", "simplified"]])
else:
    print("! Harici veri seti dosyası bulunamadı, yerleşik 20 altın standart kanun maddesi kullanılıyor.")
    df_samples = pd.DataFrame(REAL_LEGAL_PAIRS)
    raw_dataset = Dataset.from_pandas(df_samples[["original", "simplified"]])

# Eğitim (%90) ve Doğrulama (%10) Ayrımı
train_val_split = raw_dataset.train_test_split(test_size=0.1, seed=CONFIG.get("SEED", 42))
dataset_dict = DatasetDict({
    "train": train_val_split["train"],
    "validation": train_val_split["test"],
})

print(f"Eğitim Örnek Sayısı: {len(dataset_dict['train'])}")
print(f"Doğrulama Örnek Sayısı: {len(dataset_dict['validation'])}")

# Belirteçleyici (Tokenizer) Yükleme
print(f"Belirteçleyici yükleniyor: {CONFIG['MODEL_NAME']}")
tokenizer = AutoTokenizer.from_pretrained(CONFIG["MODEL_NAME"])

def preprocess_function(examples: Dict[str, List[str]]) -> Dict[str, Any]:
    """
    Metinleri model girdisi ve hedef etiket belirteçlerine dönüştürür.
    
    Args:
        examples (Dict[str, List[str]]): 'original' ve 'simplified' listeleri.
        
    Returns:
        Dict[str, Any]: Model girdi belirteçleri ve dönüştürülmüş etiketler.
    """
    # T5 modelleri için görev ön ekini ekle
    inputs = [CONFIG["TASK_PREFIX"] + str(text).strip() for text in examples["original"]]
    targets = [str(text).strip() for text in examples["simplified"]]

    model_inputs = tokenizer(
        inputs,
        max_length=CONFIG["MAX_INPUT_LENGTH"],
        padding="max_length",
        truncation=True,
    )

    labels = tokenizer(
        text_target=targets,
        max_length=CONFIG["MAX_TARGET_LENGTH"],
        padding="max_length",
        truncation=True,
    )

    # PyTorch CrossEntropyLoss'ta dolgu (pad) belirteçlerinin kayıp hesabına
    # katılmaması için belirteç kimliği -100 ile değiştirilir.
    labels_ids = labels["input_ids"]
    cleaned_labels = [
        [(label if label != tokenizer.pad_token_id else -100) for label in seq]
        for seq in labels_ids
    ]
    model_inputs["labels"] = cleaned_labels
    return model_inputs

print("Veri seti belirteçlere ayrılıyor...")
tokenized_datasets = dataset_dict.map(
    preprocess_function,
    batched=True,
    remove_columns=raw_dataset.column_names,
)
print("✓ Veri hazırlığı tamamlandı.")

# %%
# Hücre 6: Model Kurulumu (Tam İnce Ayar vs. LoRA Seçenekleri)
print(f"Temel model yükleniyor: {CONFIG['MODEL_NAME']}")

# mt5-base modelini yükle
base_model = AutoModelForSeq2SeqLM.from_pretrained(
    CONFIG["MODEL_NAME"],
    # mT5 fp16'da sayısal taşma yapıp NaN kayıp üretir; ağırlıklar float32 yüklenir.
    torch_dtype=torch.float32,
)

if CONFIG["USE_LORA"]:
    print("--- LoRA (Parameter-Efficient Fine-Tuning) Yapılandırması Aktif ---")
    # LoRA Yapılandırması: Yalnızca dikkat matrislerine düşük rank adaptasyonu ekler
    # Bu sayede model ağırlıklarının %99'u dondurulur, bellek kullanımı 4 kat azalır.
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=CONFIG["LORA_R"],
        lora_alpha=CONFIG["LORA_ALPHA"],
        target_modules=CONFIG["TARGET_MODULES"],
        lora_dropout=CONFIG["LORA_DROPOUT"],
        bias="none",
    )
    model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()
else:
    print("--- Tam İnce Ayar (Full Fine-Tuning) Aktif ---")
    model = base_model
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"Eğitilebilir parametreler: {trainable_params:,} / Toplam: {all_params:,} (100.0%)")

model.to(device)
print("✓ Model başarıyla hazırlandı.")

# %%
# Hücre 7: Eğitim Argümanları (Seq2SeqTrainingArguments)
import transformers

training_args_kwargs: Dict[str, Any] = {
    "output_dir": CONFIG["OUTPUT_DIR"],
    "per_device_train_batch_size": CONFIG["BATCH_SIZE"],
    "per_device_eval_batch_size": CONFIG["BATCH_SIZE"],
    "gradient_accumulation_steps": 4,               # Efektif batch size = 8 * 4 = 32
    "fp16": False,                                  # mT5 fp16 ile NaN kayıp üretir (bilinen sorun)
    "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),  # A100/L4 gibi GPU'larda güvenli
    "logging_steps": 100,
    "eval_steps": 500,
    "save_steps": 500,
    "warmup_steps": CONFIG["WARMUP_STEPS"],
    "learning_rate": CONFIG["LEARNING_RATE"],
    "num_train_epochs": CONFIG["NUM_EPOCHS"],
    "predict_with_generate": True,                  # Değerlendirme sırasında seq2seq üretimi yap
    "load_best_model_at_end": True,                 # En iyi skora sahip modeli yükle
    "metric_for_best_model": "rouge2",              # En iyi modeli seçmek için kriter
    "greater_is_better": True,
    "save_total_limit": 2,                          # Disk tasarrufu için son 2 kontrol noktasını tut
    "report_to": "none",                            # Harici servis raporlamasını kapat
    "generation_max_length": CONFIG["MAX_TARGET_LENGTH"],
    "generation_num_beams": 4,
}

# Transformers sürüm uyumluluğu (yeni sürümlerde eval_strategy kullanılır)
if hasattr(transformers.Seq2SeqTrainingArguments, "eval_strategy"):
    training_args_kwargs["eval_strategy"] = "steps"
    training_args_kwargs["save_strategy"] = "steps"
else:
    training_args_kwargs["evaluation_strategy"] = "steps"
    training_args_kwargs["save_strategy"] = "steps"

training_args = Seq2SeqTrainingArguments(**training_args_kwargs)
print("✓ Eğitim argümanları yapılandırıldı.")

# %%
# Hücre 8: Eğitim & Değerlendirme (Trainer ve ROUGE Metriği)
rouge_metric = evaluate.load("rouge")

def compute_metrics(eval_preds) -> Dict[str, float]:
    """
    Değerlendirme adımında ROUGE metriklerini (ROUGE-1, ROUGE-2, ROUGE-L) hesaplar.
    Negatif (-100) belirteçleri filtreleyerek Rust tokenizer OverflowError'ını engeller.
    """
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]

    vocab_size = getattr(tokenizer, "vocab_size", len(tokenizer))

    # -100 ve aralık dışı belirteçleri dolgu (pad) belirteci ile değiştir
    preds = np.where((preds >= 0) & (preds < vocab_size), preds, tokenizer.pad_token_id)
    labels = np.where((labels >= 0) & (labels < vocab_size), labels, tokenizer.pad_token_id)

    # Belirteçleri metne geri çöz (decode)
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Baştaki ve sondaki boşlukları temizle
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [label.strip() for label in decoded_labels]

    # ROUGE skorlarını hesapla
    result = rouge_metric.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=False,
        # rouge_score'un varsayılan belirteçleyicisi [a-z0-9] dışını siler; ç, ğ, ı, ö, ş, ü
        # içeren Türkçe kelimeler bölünüp bozulur. Boşluk bazlı belirteçleme kullanılır.
        tokenizer=lambda x: x.lower().split(),
    )

    # Skorları yüzde formatına dönüştür ve yuvarla
    result = {key: round(value * 100, 2) for key, value in result.items()}
    return result

# Veri toplayıcı (Data Collator)
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    pad_to_multiple_of=8 if torch.cuda.is_available() else None,
)

# Trainer başlatma
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("Eğitim başlatılıyor...")
train_result = trainer.train()
print("✓ Model eğitimi başarıyla tamamlandı!")

# En iyi modeli ve belirteçleyiciyi çıktı dizinine kaydet
print(f"Model ve belirteçleyici kaydediliyor: {CONFIG['OUTPUT_DIR']}")
trainer.save_model(CONFIG["OUTPUT_DIR"])
tokenizer.save_pretrained(CONFIG["OUTPUT_DIR"])
print("✓ Model ve belirteçleyici başarıyla kaydedildi.")

# %%
# Hücre 9: Çıkarım (Inference) ve Kapsamlı Değerlendirme
# Bu hücrede model test edilir; ROUGE, BLEU, BERTScore ve Ateşman Okunabilirlik İndeksi hesaplanır.

def atesman_okunabilirlik_skoru(metin: str) -> float:
    """
    Ateşman Türkçe Okunabilirlik Formülü:
    Skor = 198.825 - 40.175 * (Toplam Hece / Toplam Kelime) - 2.610 * (Toplam Kelime / Toplam Cümle)
    
    Ölçek:
    90 - 100: Çok Kolay
    70 - 89 : Kolay
    50 - 69 : Orta Güçlükte
    30 - 49 : Zor
    0  - 29 : Çok Zor (Klasik Kanun Metinleri Genellikle Bu Aralıktadır)
    """
    if not metin or not metin.strip():
        return 0.0

    kelimeler = re.findall(r"\b\w+\b", metin, flags=re.UNICODE)
    if not kelimeler:
        return 0.0

    unlu_harfler = set("aeıioöuüAEIİOÖUÜ")
    toplam_hece = sum(sum(1 for harf in kelime if harf in unlu_harfler) for kelime in kelimeler)

    cumleler = [c.strip() for c in re.split(r"[.!?]+", metin) if c.strip()]
    toplam_cumle = max(len(cumleler), 1)

    hece_bolu_kelime = toplam_hece / len(kelimeler)
    kelime_bolu_cumle = len(kelimeler) / toplam_cumle

    skor = 198.825 - (40.175 * hece_bolu_kelime) - (2.610 * kelime_bolu_cumle)
    return round(skor, 2)


def model_ile_sadelestir(
    metin: str,
    test_model,
    test_tokenizer,
    max_length: int = 256,
    num_beams: int = 4,
) -> str:
    """Tekil bir hukuki metni eğitilen modelle sadeleştirir."""
    girdi_metni = CONFIG["TASK_PREFIX"] + metin.strip()
    girdi_belirtecleri = test_tokenizer(
        girdi_metni,
        return_tensors="pt",
        max_length=CONFIG["MAX_INPUT_LENGTH"],
        truncation=True,
    ).to(device)

    with torch.no_grad():
        cikti_ids = test_model.generate(
            input_ids=girdi_belirtecleri["input_ids"],
            attention_mask=girdi_belirtecleri.get("attention_mask"),
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
        )

    return test_tokenizer.decode(cikti_ids[0], skip_special_tokens=True).strip()


# Test için modelin değerlendirme moduna alınması
model.eval()

# Değerlendirme Metrikleri Kütüphaneleri
sacrebleu_metric = evaluate.load("sacrebleu")
bertscore_metric = evaluate.load("bertscore")

test_ornekleri = REAL_LEGAL_PAIRS[:5]
tahminler: List[str] = []
referanslar: List[str] = []

print("\n" + "=" * 80)
print("TEST ÖRNEKLERİ VE KARŞILAŞTIRMALI ANALİZ")
print("=" * 80)

for idx, ornek in enumerate(test_ornekleri, 1):
    orijinal = ornek["original"]
    referans = ornek["simplified"]
    kaynak = ornek["source"]

    # Model çıkarımı
    uretilen_sade = model_ile_sadelestir(orijinal, model, tokenizer)
    tahminler.append(uretilen_sade)
    referanslar.append(referans)

    # Okunabilirlik skorları
    skor_once = atesman_okunabilirlik_skoru(orijinal)
    skor_sonra = atesman_okunabilirlik_skoru(uretilen_sade)

    print(f"\n[Örnek {idx}] Kaynak: {kaynak}")
    print(f"Orijinal Metin       : {orijinal}")
    print(f"Orijinal Ateşman Skor: {skor_once} (Düşük = Ağır Hukuk Dili)")
    print(f"Model Sadeleştirmesi : {uretilen_sade}")
    print(f"Sade Ateşman Skor    : {skor_sonra} (Artış = Daha Kolay Okunabilir)")
    print(f"Referans Hedef       : {referans}")
    print("-" * 80)

# Genel Metrik Hesaplamaları
print("\n" + "=" * 80)
print("GENEL BAŞARIM METRİKLERİ")
print("=" * 80)

# 1. ROUGE
rouge_sonuc = rouge_metric.compute(predictions=tahminler, references=referanslar)
print(f"ROUGE-1: {rouge_sonuc['rouge1'] * 100:.2f}")
print(f"ROUGE-2: {rouge_sonuc['rouge2'] * 100:.2f}")
print(f"ROUGE-L: {rouge_sonuc['rougeL'] * 100:.2f}")

# 2. BLEU
bleu_sonuc = sacrebleu_metric.compute(predictions=tahminler, references=[[r] for r in referanslar])
print(f"BLEU Skoru: {bleu_sonuc['score']:.2f}")

# 3. BERTScore (Türkçe BERT modeli ile anlamsal benzerlik)
try:
    bert_sonuc = bertscore_metric.compute(
        predictions=tahminler,
        references=referanslar,
        model_type="dbmdz/bert-base-turkish-cased",
        device=str(device),
    )
    print(f"BERTScore (F1 Ortalama): {np.mean(bert_sonuc['f1']):.4f}")
except Exception as bert_err:
    print(f"BERTScore hesaplanırken hata oluştu: {bert_err}")

# %%
# Hücre 10: Modeli Dışa Aktarma ve İndirme (Export)
# Bu hücrede model Google Drive'a kalıcı olarak kaydedilir ve yerel bilgisayara
# indirilmek üzere zip arşivi oluşturulur.

export_dir = CONFIG["OUTPUT_DIR"]
archive_name = "/content/hukuki_model_export"

print(f"Model dizini arşivleniyor: {export_dir}")
try:
    zip_path = shutil.make_archive(archive_name, "zip", export_dir)
    print(f"✓ Model başarıyla arşivlendi: {zip_path}")
    print(f"Arşiv Dosya Boyutu: {os.path.getsize(zip_path) / 1024**2:.2f} MB")

    # Google Colab üzerinden doğrudan tarayıcıya indirme kodu:
    try:
        from google.colab import files
        print("\nModel arşivini tarayıcınıza indirmek için aşağıdaki satırı çalıştırabilirsiniz:")
        print("files.download(zip_path)")
    except ImportError:
        print(f"Model yerel olarak şuraya kaydedildi: {zip_path}")

except Exception as export_err:
    print(f"Dışa aktarma sırasında hata: {export_err}")

print("\n" + "=" * 80)
print("TEBRİKLER! HUKUKİ METİN SADELEŞTİRME MODEL EĞİTİMİ VE DIŞA AKTARIMI TAMAMLANDI.")
print(f"Model dizini: {export_dir}")
print("Yerel projede kullanmak için:")
print("from src.model import load_model")
print(f"simplifier = load_model('{export_dir}')")
print("=" * 80)
