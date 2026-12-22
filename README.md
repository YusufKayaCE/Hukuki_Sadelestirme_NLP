# Türkçe Hukuki Metin Sadeleştirme (Turkish Legal Text Simplification)

> **v2 güncellemesi (17.11.2026):** Eski model (`hukuki_model/`) sözlük kurallarıyla üretilmiş verilerle
> eğitildiği için metni gerçekten sadeleştirmiyordu (doğrulamada ROUGE-L 99 = kopyalama). Yeni model
> yalnızca internetten çekilen **gerçek, insan yazımı** verilerle eğitilir; hiçbir hedef metin LLM ile üretilmez.
> Değiştirilen dosyaların eski halleri `_yedek_20261117/` klasöründedir.

## Hızlı başlangıç (v2)

```bash
pip install -r requirements.txt

# 1) Gerçek paralel veri: eski kanun -> dili sadeleştirilmiş yeni kanun (818->6098, 765->5237, 6762->6102 ...)
#    Kanun metinlerini indirir (WIPO Lex + Hugging Face; robots.txt'ye uyar), maddeleri ve cümleleri eşleştirir.
python scripts/kanun_paralel_veri_indir.py
#    Elle eklemek isterseniz: data/external/kanunlar/<kanun_no>.pdf veya .txt (ör. 743.pdf, 1086.pdf)

# 2) Madde düzeyinde eğitim / doğrulama / test bölmesi (test kümesi eğitime asla girmez)
python scripts/sade_veri_hazirla.py

# 3) (İsteğe bağlı) Yargıtay karar -> hukukçu özeti çiftleri (ek görev)
python scripts/gercek_veri_indir.py

# 4) Colab'da eğit: notebooks/colab_egitim_sade_v2.ipynb
#    Drive'a (MyDrive/hukuki_sadelestirme/) yüklenecekler: data/processed/egitim_gercek.csv,
#    dogrulama_gercek.csv, test_gercek.csv (isteğe bağlı real_training_pairs.csv)
#    Çıkan hukuki_model_v2/ klasörünü proje klasörüne koyun.

# 5) Değerlendir (SARI, Ateşman, kopyalama oranı; eski modelle karşılaştırmak için --model hukuki_model)
python scripts/modeli_degerlendir.py

# 6) Arayüz (hukuki_model_v2 varsa otomatik onu kullanır)
streamlit run app.py

# Testler
python -m pytest tests -q
```

### v2'de neler değişti
- **Değerlendirme:** `src/metrics.py` içine SARI (`calculate_sari`, `corpus_sari`) eklendi. Referans
  yokken ROUGE/BLEU artık kalite gibi gösterilmiyor; arayüz okunabilirlik, kopyalama oranı, uzunluk oranı
  ve (isteğe bağlı) anlam korunumunu gösteriyor. Uydurma yedek metrikler kaldırıldı.
- **Veri:** `scripts/kanun_paralel_veri_indir.py` eski ve yeni kanun metinlerini cümle düzeyinde
  eşleştirir (benzerlik + madde eşleşmesi, karşılıklı en iyi eşleşme, eski terim sayısı azalmalı).
  Test kümesi (`test_gercek.csv`) ayrılmış kanun maddeleri + projenin 17 altın çiftinden oluşur.
- **Sözlük:** Ek almış terimler artık bozulmuyor (`kararında` → `yargı kararı` hatası giderildi),
  günlük dilde bilinen kelimeler (karar, hapis, borçlu…) değiştirilmiyor, arayüzde terimler korunup
  sade karşılığı `[...]` içinde ekleniyor. 53 eski/ağdalı terim eklendi (müstecir, muaccel, tereke…).
- **Hız:** Cümleler tek tek değil toplu (batch) üretiliyor; `max_new_tokens` girdi uzunluğuna göre
  sınırlanıyor; tekrar engelleme (`no_repeat_ngram_size=3`); GPU'da bf16; CPU'da isteğe bağlı int8
  (`HUKUK_CPU_INT8=1`); BERTScore arayüzde varsayılan kapalı.
- **Eğitim:** `notebooks/colab_egitim_sade_v2.ipynb` – cümle düzeyi sadeleştirme, en iyi model SARI
  ile seçilir, erken durdurma, isteğe bağlı Yargıtay özet görevi (`özetle: ` ön eki) ile veri arttırımı.
- Eski defterler (`colab_training`, `colab_egitim_gercek_veri`) referans için duruyor; yeni eğitimde kullanmayın.


Bu proje, Türk hukuku metinlerinin (kanunlar, mahkeme kararları, sözleşmeler ve yönetmelikler) anlaşılabilirliğini artırmak ve otomatik metin sadeleştirme modellerini eğitip değerlendirmek amacıyla geliştirilmiş Türkçe NLP altyapısıdır.

## Proje Yapısı

```
hukuki_metin_sadelestirme/
│
├── requirements.txt            # Python bağımlılıkları
├── README.md                   # Proje dokümantasyonu
│
└── src/
    ├── __init__.py             # Paket başlatıcı ve dışa aktarımlar
    ├── preprocessor.py         # Hukuki metin ön işleme ve cümle bölme modülü
    └── metrics.py              # Ateşman, ROUGE, BLEU, BERTScore değerlendirme modülü
```

## Modüller ve Özellikler

### 1. `src/preprocessor.py`
- `clean_text(text: str) -> str`: Fazla boşlukları temizler, Unicode NFKC normalizasyonu yapar ve yaygın Türkçe kodlama bozulmalarını (mojibake) düzeltir.
- `split_sentences(text: str) -> list[str]`: Hukuki kısaltmaları (`m.`, `md.`, `f.`, `b.`, `TMK.`, `TCK.`, `CMK.`, `HMK.`, `İİK.`), madde/fıkra atıflarını (`m. 123/2`), tarihleri (`01.01.2024`) ve numaralı listeleri koruyarak Türkçe cümleleri ayrıştırır.
- `split_long_sentences(text: str, max_words: int = 40) -> list[str]`: Aşırı uzun hukuki cümleleri noktalı virgül ve bağlaçlar (`bununla birlikte`, `bu nedenle`, `dolayısıyla`, `ancak`, `fakat`, `ve`, `veya`) üzerinden böler.
- `extract_articles(text: str) -> list[dict]`: Kanun veya sözleşme metinlerinden madde numaralarını, başlıklarını ve içeriklerini yapısal sözlükler halinde çıkarır.
- `normalize_legal_text(text: str) -> str`: Tüm ön işleme adımlarını birleştiren uçtan uca boru hattı.
- `read_document(file_path: str) -> str`: PDF, DOCX ve TXT dosyalarını otomatik kodlama algılama ile okur.

### 2. `src/metrics.py`
- `count_syllables_turkish(word: str) -> int`: Türkçe sesbilimi kurallarına uygun hece sayımı. Sayıların okunuşunu, kısaltmaları ve alıntı sözcüklerdeki ardışık ünlüleri (hiatus) destekler.
- `atesman_readability(text: str) -> dict`: Ender Ateşman (1997) Okunabilirlik İndeksini hesaplar ve zorluk derecesini belirler.
- `calculate_rouge(reference: str, hypothesis: str) -> dict`: Harici bağımlılık gerektirmeden ROUGE-1, ROUGE-2 ve ROUGE-L skorlarını hesaplar.
- `calculate_bleu(reference: str, hypothesis: str) -> dict`: Chen & Cherry yumuşatma ve Papineni kısalık cezası ile 1-4 gram BLEU hesaplar.
- `calculate_bertscore(references: list[str], hypotheses: list[str], model_name: str) -> dict`: Türkçe BERT (`dbmdz/bert-base-turkish-cased`) ile anlamsal benzerlik ölçer.
- `readability_improvement(original: str, simplified: str) -> dict`: İki metin arasındaki Ateşman skor farkını ve yüzdesel iyileşmeyi hesaplar.
- `full_evaluation(original: str, simplified: str, reference: str = None) -> dict`: Tüm metrikleri bir arada sunan kapsamlı değerlendirme raporu.
- `batch_evaluation(pairs: list[dict]) -> pd.DataFrame`: Çoklu metin çiftlerini toplu olarak değerlendirip pandas DataFrame olarak raporlar.

## Gerçek (İnsan Yazımı) Eğitim Verisi

`data/raw/training_pairs.csv` içindeki hedef metinlerin büyük kısmı sözlük kurallarıyla üretilmiştir
(`pair_type = kural_tabanli`). Yalnızca insanların yazdığı çiftlerle eğitim için:

```bash
python scripts/gercek_veri_indir.py
```

Çıktı: `data/processed/real_training_pairs.csv` (~5.4K çift)
- **Yargıtay karar özetleri** – [altaidevorg/turkish-yargitay-ruling-summarizations](https://huggingface.co/datasets/altaidevorg/turkish-yargitay-ruling-summarizations): kararın tam metni → hukukçuların yazdığı ÖZET. Lisans belirtilmemiştir; ticari kullanım öncesi kontrol edin.
- **Altın standart kanun maddesi çiftleri** (17 adet, `src/data_collector.py`).
- Ek olarak `data/external/hukuk_terimleri_sozlugu.csv` – [istaken/turkish-legal-terms-dictionary](https://huggingface.co/datasets/istaken/turkish-legal-terms-dictionary) (CC0) terim açıklamaları için indirilir.

`notebooks/colab_training.py` bu dosyayı otomatik olarak önceliklendirir.
