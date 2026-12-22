# Ayrıntılı teknik notlar

Kısa tanıtım ve kurulum [README](../README.md) içindedir. Bu dosyadaki komutlar ve yollar proje köküne göredir.

Türkçe hukuki metni (özellikle günümüz kanun dilini) sade Türkçeye çeviren bir model, bu modelin çıktısını denetleyen
kurallar ve yerel bir web arayüzü.

**Sonuç hukuki danışmanlık yerine geçmez.** Etkin model `hukuki_model_e5_son`; bu model için insan değerlendirmesi henüz
yapılmadı. Bağımsız insan değerlendirmesinde (100 cümle, 2 değerlendirici) önceki model `hukuki_model_e3`
üç hedeften yalnız birini tutturdu:

| Ölçüt | Hedef | `hukuki_model_e3` | |
|---|---|---|---|
| Anlamı bozulan çıktı | en çok %10 | %20 | geçmedi |
| Sadelik | en az 3/5 | 2,50 | geçmedi |
| Dil | en az 2,5/3 | 2,58 | geçti |

Ayrıntı: `data/processed/degerlendirme_v3/SONUC_OZETI.md`. Koruma kuralları bu ölçümden sonra sıkılaştırıldı; yeni hâlinin
insan ölçümü yapılmadı.

Eski E1/E3 çıktıları yeniden denetlendi. Kaynaktan farklı ve en az bir değerlendiricinin anlam puanı sıfır olan
41 adayın 7'si ret kuralları veya NLI ile işaretlendi. Düşen ifadeler ve diğer uyarılar da sayıldığında 8 aday
işaretlendi. İki değerlendiricinin tam puan verdiği 97 değişmiş adayın 8'i de işaretlendi. Bu sayılar daha önce
seçilmiş çıktılara aittir. Yeni bir kör değerlendirme için yeni örnekler gerekir. `python -X utf8 scripts/koruma_olc.py`
yerel NLI ile bu hesabı tekrarlar.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt          # denenmiş kesin sürümler: requirements-kilit.txt
streamlit run app.py                     # ya da calistir_arayuz.bat
python -m pytest                         # testler
```

- Model klasörü `hukuki_model_e5_son/` proje kökünde durmalıdır. Büyük olduğu için (1,5 GB) git'e eklenmez; klasör yoksa
  uygulama yalnız sözlükle çalışır.
- Arayüz yalnız bu bilgisayardan açılır (`.streamlit/config.toml`).
- İşlemcide bir cümle yaklaşık 2-6 saniye sürer. İlerleme ve durdurma düğmesi vardır.
- Belge yükleme: PDF, DOCX, TXT, en çok 20 MB. Taranmış (yazısı resim olan) PDF okunmaz.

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

| Ortam değişkeni | Etkisi |
|---|---|
| `HUKUK_NLI_KLASORU` | Modelin aranacağı klasör (varsayılan `~/.cache/hukuk_e5_nli/<sürüm>`) |
| `HUKUK_NLI=0` | Karşılaştırmayı kapatır |
| `HUKUK_CPU_INT8=1` | İşlemcide modeli küçültülmüş sayılarla çalıştırır |
| `HUKUK_DEGERLENDIRME_DOSYASI` | Arayüzdeki değerlendirme formunun yazacağı CSV |

## Nasıl çalışır?

1. **Bölme** (`src/preprocessor.py`): Metin cümlelere ayrılır. Paragraflar, tırnaklar, `m²` gibi yazımlar ve "MADDE 49-"
   gibi başlıklar olduğu gibi kalır.
2. **Üretim** (`src/model.py`): VBART-Large tabanlı model her cümleyi yeniden yazar.
3. **Koruma** (`src/anlam_koruma.py`, `uretim_koruma.py`, `sade_filtreler.py`): Sayı, süre, olumsuzluk, madde atfı, bent,
   istisna, taraf ya da kip değişmişse öneri kullanılmaz, **özgün cümle kalır**. Tekrar eden ve yarım kalan üretimler de
   reddedilir.
4. **Alternatif** (`src/alternatif.py`): Reddedilen kimi cümleler için kaynaktan küçük, güvenli değişikliklerle ikinci bir
   öneri kurulur.
5. **Uyarı** (`src/son_koruma.py`, `src/nli.py`): Şüpheli ama kesin olmayan farklar kullanıcıya gösterilir; metin değişmez.

Uyarı çıkmaması metnin doğru olduğunu göstermez. Model Osmanlıca ağırlıklı eski metinlerde ve mahkeme kararlarında
zayıftır.

Model yerine **sözlük modu** da seçilebilir: `data/legal_dictionary.json` içindeki 167 terimin yanına sade karşılığını ekler,
cümleyi değiştirmez.

## Veri nereden geliyor?

Eğitim hedeflerinin çoğu **yapay zekâ üretimidir**, insan yazımı değildir. Kaynak cümleler gerçek kanun maddeleridir.

| Dosya (`data/processed/`) | İçerik | Kim yazdı? |
|---|---|---|
| `sentetik_modern_sade.csv` | 2.695 günümüz kanunu → sade çift | Hedefler: yapay zekâ. Kurallar ve yapay zekâ hakemleri süzdü |
| `egitim_gercek.csv` | 758 eski kanun → yeni kanun çifti | İki metin de kanun koyucunun |
| `e5_aday/e5_son/` | Son E5: 3.240 eğitim, 300 doğrulama, 9.000 hedefsiz cümle | Hedefler: yapay zekâ; hukukçu onayı yok |
| `test_modern_kaynak_v4.csv` | Yeni kör test, 137 kaynak cümle | Eğitim, doğrulama ve havuzda maddesi yok |
| `e5_aday/deney_v10/egitim.csv` | E5 için 3.081 çift | Hedefler: yapay zekâ. Kural, NLI ve metin incelemesi; hukukçu onayı yok |
| `test_modern_insan.csv`, `test_modern_insan_v2.csv` | 128 ve 124 test çifti | Yapay zekâ taslağını proje sahibi düzeltip onayladı |
| `test_eski_yeni_v2.csv`, `test_gercek.csv` | Eski → yeni kanun testleri | Kanun koyucu; `test_gercek` 17 "altın" çift de içerir |

- E3 eğitiminde 2.395 yapay zekâ çifti ve 611 eski → yeni çift kullanıldı.
- Eski `egitim_gercek.csv` ve `egitim_gercek_v2.csv` dosyalarında referans adayları da hesaba katıldığında metin veya
  madde çakışması olan 36 ve 51 satır var. Bunlar tarihsel dosya sayılarıdır. Modellerin eğitime gerçekten aldığı
  satırlar ilave filtrelere bağlıdır. V1 sonuçlarını bağımsız genelleme kanıtı olarak kullanmayın.
- Test dosyaları mühürlüdür (`.sha256`) ve değiştirilmez. Test cümleleri `scripts/korunan_testler.py` ile eğitimden ayrılır.
- `src/altin_ciftler.py` içindeki 17 "altın" çiftin bazıları anlamı değiştiriyor. Ayrı düzeltme önerileri hukukçu onayı bekliyor.
- `data/raw/` ve `hukuki_model/` ilk dönemden kalmadır (sözlük kurallarıyla üretilmiş hedefler), yeni eğitimde kullanılmaz.

## Klasörler

| Yer | İçerik |
|---|---|
| `app.py` | Streamlit arayüzü |
| `src/` | Ön işleme, model, koruma kuralları, sözlük, ölçütler |
| `scripts/` | Veri hazırlama, değerlendirme ve paketleme betikleri |
| `notebooks/` | Colab defterleri (`notebooks/README.md`) |
| `tests/` | Güncel testler |
| `arsiv/e5/` | Bitmiş E5 aşamalarının betikleri, o günkü kurallar ve testleri |
| `data/processed/inceleme_listeleri/` | Hukukçunun bakması gereken çiftler |
| `HANDOFF.md`, `DEGISIKLIK_NOTLARI.txt` | Güncel durum özeti; ayrıntılı geçmiş |

## Sık kullanılan komutlar

```bash
python scripts/modeli_degerlendir.py --sinir 20    # etkin modeli testlerde ölç (SARI, okunabilirlik, kopyalama)
python scripts/inceleme_listeleri.py               # hukukçu listesi ve 100 çiftlik örnek
python scripts/inceleme_listeleri.py --rapor       # doldurulan örneğin sonucu
python -X utf8 scripts/e5_paketle.py --denetle     # E5 eğitim paketi güncel kurallarla aynı mı?
python -X utf8 -m pytest arsiv/e5/tests -q         # arşiv testleri (ayrı çalıştırılır)
python -X utf8 arsiv/e5/calistir.py <betik>        # arşivdeki bir betik
```

Veri üreten betikler var olan farklı bir çıktının üzerine yazmaz, durur. `--yenile` verilirse önce tarihli kopya alır.

### E5 eğitimi

İki E5 var. Uygulamada son E5 etkin.

- **İlk E5** (`hukuki_model_e5_hizli`, Drive'da): mT5-base, `deney_v10` verisiyle eğitildi ve kaydedildi. Kalite eşiklerini
  geçmedi.
- **Son E5** (`hukuki_model_e5_son`): taban model VBART-Large. Paket `data/processed/e5_aday/e5_son`, Drive klasörü `e5_son`.
  `E5_son.ipynb` dosyasını Colab'da A100 ile açıp "Tümünü çalıştır" deyin. Paket `scripts/e5_son_paketle.py` ile üretilir,
  `--denetle` ile sınanır. Bağlantı koparsa aynı komut birinci aşama bittiyse oradan sürer.

Son E5 eğitildi. İnsan testi v2'de ham SARI 50,22 (E3 47,56), v4 kör testinde kritik uyarı %2,2 (E3 %11,7). SARI farkının
%95 aralığı sıfırı içeriyor (-0,46 ile 5,79). Kullanıcı kararıyla etkinleştirildi; insan değerlendirmesi henüz yapılmadı.

Uygulama ışındaki 4 adayı birlikte alır. İlk aday denetimden geçmezse, kuralları ve sıkı NLI şartını geçen
sıradaki aday kullanılır; yoksa özgün cümle kalır (`src/model.py`, `_adaydan_sec`). Ölçümler ve denenip bırakılan puanla seçim `DEGISIKLIK_NOTLARI.txt`
42. aşamada.

#### İlk E5'in paketi (deney_v10)

Güncel paket `data/processed/e5_aday/deney_v10` ve deney kimliği `b3e142ceb052`.
V9'daki 51 kritik uyarıyı tek tek gözden geçirdik. İki hedefte anlam ayrıntısı kaybı ve on hedefte
belirsizlik giderildi. Diğer 39 hedef korundu. Doğrulama dosyası, kaynaklar ve sıra V9 ile aynı.

[41. aşama raporu](../data/processed/e5_aday/inceleme_41/RAPOR.txt) her kaydın gerekçesine ve
ikinci okuma formuna eşlik eder. `python -X utf8 scripts/e5_inceleme_41.py --nli` üç taramayı tekrarlar.
Kritik uyarı sayısı V9 metinlerinde yeni kurallarla 51'den 34'e, V10 metinlerinde 23'e indi. Kalanlar
metin incelemesinde eşdeğer bulundu. Bu kararlar bağımsız insan onayı bekliyor. Uyarı sayıları model performansını ölçmez.

[Önceki 141 kayıt](../data/processed/e5_aday/inceleme_40/RAPOR.txt) V9'a aittir. V8 ve V9 için
`scripts/e5_inceleme_39.py` ve `scripts/e5_inceleme_40.py` tarihsel kuralları V9 paketinden okur.
V9'da değişen 297. doğrulama hedefi nedeniyle önceki çıktıları karşılaştırırken aynı referansı kullanın.

Paket içindeki 3.081 eğitim ve 436 doğrulama satırı birbirlerine, yedi korunan kümeye ve yeni
referans adaylarına karşı denetlenir.
Denetim, kayıtlı madde kimliğini ve boşlukları düzenlenmiş kaynak ve hedef metin eşitliğini kullanır.
Yeniden ifade edilmiş yakın kopyalar ayrıca incelenmelidir.

1. `python -X utf8 scripts/e5_paketle.py --denetle` ile mevcut paketi doğrulayın. Parametresiz komut yalnız
   hedef klasör yoksa paket üretir. Eski paketler sürüm geçmişi için saklanır.
2. `requirements-egitim.txt` ile oluşturulmuş ayrı ortamda ve yerel NLI dosyalarıyla
   `python -X utf8 scripts/e5_paket_kuru.py` defterin 4–6. kod hücrelerini sınar. Kopya çıktısının elendiğini
   kontrol eder. GPU eğitimi başlatmaz.
3. Öncelikli insan incelemeleri ve kısa pilot sonrasında tam eğitim kararı verin. `BASLA.txt` içindeki Drive
   hedefi `e5_deney_v13`. **7. kod hücresi varsayılan olarak 8 tur eğitim başlatır.** Kısa pilotta ayrı bir
   defter kopyası, farklı deney dizini ve daha az tur kullanın. Pilot kontrol noktalarını tam eğitime taşımayın.
4. Son E5 için E3 ile aynı yeni kaynaklarda kör insan değerlendirmesi yapın.

## Lisanslar

Bu projenin kendi lisansı henüz seçilmedi; seçilene kadar başkalarına kullanım izni verilmiş sayılmaz. Dışarıdan gelenler
(Hugging Face sayfalarındaki bilgi, 2026-12-22):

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

Paylaşmadan önce bakılması gereken iki konu daha var: yapay zekâ ile üretilen çiftler için o hizmetlerin (Gemini, GPT, Claude,
Gemma) kullanım koşulları ve eğitilmiş ağırlıkların bu veriyle birlikte paylaşılıp paylaşılamayacağı.
