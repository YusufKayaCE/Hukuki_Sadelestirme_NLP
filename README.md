# Türkçe Hukuki Metin Sadeleştirme

Günümüz kanun dilini anlamını koruyarak sade Türkçeye çeviren bir doğal dil işleme projesi. Afyon Kocatepe Üniversitesi
Doğal Dil İşleme dersi dönem projesi, 2026. Hazırlayan: Yusuf Talha Kaya.

| | |
|---|---|
| **Problem** | Kanun cümleleri uzun ve ağır terimlidir; hukuk eğitimi almamış kişiler anlamakta zorlanır |
| **Girdi** | Türkçe hukuki metin (yapıştırma, PDF, DOCX veya TXT) |
| **Çıktı** | Cümle cümle sadeleştirilmiş metin, anlam uyarıları, terim açıklamaları ve okunabilirlik puanı |
| **Sınırlar** | Kanun dilinde ölçüldü. Mahkeme kararı, sözleşme ve Osmanlıca ağırlıklı metinde başarısı gösterilmedi |

Sonuç hukuki danışmanlık yerine geçmez.

## Çalıştırma

Python 3.11 ile denendi. Ekran kartı gerekmez.

```bash
git clone https://github.com/YusufKayaCE/Hukuki_Sadelestirme_NLP.git
cd Hukuki_Sadelestirme_NLP
python -m venv .venv
.venv\Scripts\activate                    # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt           # denenmiş kesin sürümler: requirements-kilit.txt
streamlit run app.py                      # http://localhost:8501
python -m pytest                          # testler
```

**Model:** Eğitilmiş model 1,5 GB olduğu için depoda değildir. `hukuki_model_e5_son` klasörünü proje sahibinden isteyip
proje köküne koyun. Klasör yoksa uygulama hata vermez, yalnız terimlerin açıklamasını ekleyen sözlük moduyla çalışır.

### Anlam karşılaştırma modeli

İsteğe bağlı ikinci bir model (339 MB) özgün cümle ile sade cümleyi iki yönde karşılaştırır ve farklı bulursa uyarır.
Uygulama bu modeli kendiliğinden indirmez; yoksa sonucun altında bunu yazar. Bir kez kurmak için:

```python
import shutil
from huggingface_hub import hf_hub_download
from src import nli

nli.klasor().mkdir(parents=True, exist_ok=True)
for ad in ("tokenizer.json", "onnx/model_quantized.onnx"):
    yol = hf_hub_download("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", ad, revision=nli.REV)
    shutil.copy(yol, nli.klasor())
```

## Nasıl çalışır?

1. Metin cümlelere ayrılır (`src/preprocessor.py`).
2. VBART-Large tabanlı model her cümleyi yeniden yazar (`src/model.py`).
3. Kurallar sayı, süre, olumsuzluk, kip, atıf, istisna ve taraf değişimini denetler. Ağır fark varsa öneri kullanılmaz,
   özgün cümle kalır (`src/anlam_koruma.py`, `src/uretim_koruma.py`, `src/sade_filtreler.py`).
4. Kesin olmayan farklar kullanıcıya uyarı olarak gösterilir (`src/son_koruma.py`, `src/nli.py`).

| Girdi | Modelin çıktısı |
|---|---|
| Taraflardan her birinin, belirsiz süreli sözleşmeyi fesih sürelerine uyarak feshetme hakkı vardır. | Taraflardan her biri, belirsiz süreli sözleşmeyi fesih sürelerine uyarak feshedebilir. |
| Tebliğ giderleri, temyiz dilekçesiyle birlikte, temyiz talebinde bulunandan peşin olarak alınır. | Tebliğ giderleri, temyiz dilekçesiyle birlikte temyiz isteyenden peşin alınır. |
| **Hata örneği:** Paydaşlardan her biri, bölünemeyen ortak menfaatlerin korunmasını diğer paydaşları temsilen sağlayabilir. | Paydaşların her biri, bölünemeyen ortak çıkarların korunması için diğer paydaşların onayını verebilir. *(“temsilen” anlamı bozuldu, kurallar yakalamadı)* |

## Sonuçlar

124 cümlelik insan onaylı test, koruma kuralları uygulanmadan. Yüksek değer daha iyidir.

| Sistem | SARI | BLEU | Ateşman |
|---|---|---|---|
| Kopyalama (özgün metin) | 21,08 | 45,31 | 29,65 |
| E0, başlangıç modeli (mT5-base) | 30,89 | 40,44 | 30,53 |
| E3 (mT5-base) | 47,56 | 40,91 | 37,29 |
| **Son E5 (VBART-Large), etkin** | **50,22** | 40,47 | **39,12** |

- Son E5 ile E3 arasındaki SARI farkı istatistiksel olarak kesin değildir (%95 aralık −0,46 ile 5,79).
- 137 cümlelik kör testte kuralların ağır anlam farkı bulduğu çıktı E3'te %11,7, son E5'te %2,2'dir.
- İki kişinin 100 cümlede yaptığı değerlendirmede E3, üç hedeften yalnız dil hedefini tutturdu: anlamı bozulan çıktı %20
  (hedef en çok %10), sadelik 2,50/5 (hedef en az 3), dil 2,58/3 (hedef en az 2,5).
- **Son E5 için insan değerlendirmesi henüz yapılmadı.**

## Veri ve kaynaklar

Kaynak cümleler gerçek kanun maddeleridir. Eğitimdeki sade karşılıkların çoğunu yapay zekâ yazdı; çiftler kurallar ve yapay
zekâ hakemleriyle süzüldü. İnsan testlerinde yapay zekâ taslağını proje sahibi düzeltip onayladı.

| Kaynak | Kullanım | Lisans |
|---|---|---|
| `google/mt5-base` | E0-E4 ve ilk E5'in tabanı | Apache-2.0 |
| `vngrs/VBART-Large-Base` | Son E5'in tabanı | **CC BY-NC-SA 4.0**: ticari kullanım yasak, kaynak gösterilir, türev aynı lisansla paylaşılır |
| `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | Anlam karşılaştırma | MIT |
| `dbmdz/bert-base-turkish-cased` | İsteğe bağlı BERTScore | MIT |
| `Qwen/Qwen3-14B` | İnsan testi v1 taslağı | Apache-2.0 |
| `hasankursun/turkish-legislation-corpus` | Güncel kanun metinleri | CC-BY-4.0 (kaynak gösterilmeli) |
| `istaken/turkish-legal-terms-dictionary` | Terim açıklamaları | CC0-1.0 |
| `altaidevorg/turkish-yargitay-ruling-summarizations` | Yargıtay özetleri | **Belirtilmemiş**; E3 ve E5 eğitiminde kullanılmadı |
| WIPO Lex | Eski kanun metinleri | Sitenin kullanım koşulları okunmalı |

Yöntem ve ölçüt yayınları: mT5 (Xue ve ark., 2021), VBART (Turker ve ark., 2024), SARI (Xu ve ark., 2016), BLEU (Papineni ve
ark., 2002), Ateşman okunabilirlik formülü (1997).

**Depoda bulunmayan veriler ve erişim yolu:**

| Veri | Neden yok? | Nasıl alınır? |
|---|---|---|
| Yargıtay karar özetleri (`data/external/yargitay_ozet.jsonl`, `data/processed/real_training_pairs.csv`) | Lisansı belirtilmemiş | `python scripts/gercek_veri_indir.py`, [Hugging Face sayfası](https://huggingface.co/datasets/altaidevorg/turkish-yargitay-ruling-summarizations) |
| Güncel kanun metinleri (`data/external/kanunlar/turkish_legislation_cleaned.jsonl`) | Büyük | `python scripts/kanun_paralel_veri_indir.py`, [Hugging Face sayfası](https://huggingface.co/datasets/hasankursun/turkish-legislation-corpus) |
| Model ağırlıkları (`hukuki_model_*`) | Büyük | Proje sahibinden |

Yargıtay özetleri yalnız ilk denemelerde kullanıldı; E1 ve sonraki modellerin eğitiminde yoktur.

## Üretken yapay zekâ kullanımı

- **Veri:** Sade karşılıkların ve test taslaklarının yazılması (Gemma, Qwen ve sohbet ajanları), çiftlerin denetlenmesi
  (Gemma, Gemini, GPT, Claude).
- **Yazılım:** Kod, test, hata inceleme ve belgeleme desteği (Claude, Codex).
- **Değerlendirme:** 50 cümlelik kör ön okuma (Claude). İnsan değerlendirmesinin yerine sayılmadı.

## Klasörler

| Yer | İçerik |
|---|---|
| `app.py`, `src/` | Arayüz; ön işleme, model, koruma kuralları, sözlük ve ölçütler |
| `scripts/`, `notebooks/` | Veri hazırlama ve ölçme betikleri; Colab eğitim defterleri |
| `data/` | Sözlük, eğitim ve test verisi |
| `tests/` | Testler |
| `docs/AYRINTILAR.md` | Eğitim, veri dosyaları, ortam değişkenleri ve komutların ayrıntısı |
| `DEGISIKLIK_NOTLARI.txt`, `arsiv/`, `_yedek_20261117/` | Denemelerin kaydı ve eski sürümler |

Projenin kendi lisansı henüz seçilmedi. Son E5, tabanı VBART-Large nedeniyle CC BY-NC-SA 4.0 koşullarına bağlıdır.
