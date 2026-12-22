# HANDOFF — Hukuki Dil Sadeleştirme (2026-12-22)

Yanıtlar Türkçe ve kısa (kullanıcı tercihi). Ayrıntılı kayıt: `.scratch/modern-sadelestirme-deneyi/spec.md` (S38 = günlük; S20 = kazanan kuralı; bölüm 4 = uygulama sırası). E5 günlüğü ve son inceleme düzeltmeleri: `DEGISIKLIK_NOTLARI.txt` (başında güncel durum, sonunda 42. aşama). Bu dosya özettir; E0-E4 için spec, sonrası için değişiklik defteri geçerlidir. Kurulum ve kullanım: `README.md`.

## 1. Proje amacı ve mevcut durum

- Amaç: Türkçe hukuki metni (özellikle günümüz kanun dili) mT5-base ile sade Türkçeye çevirmek; Streamlit arayüzü `app.py`.
- Eğitim verisi: sentetik modern→sade çiftleri (hakem zinciriyle süzülmüş, `data/processed/sentetik_modern_sade.csv`, 2.695 çift) + gerçek eski→yeni kanun çiftleri.
- **Durum:** Etkin model `hukuki_model_e5_son` (2026-12-22, kullanıcı kararı; proje kökünde, `src/model.py` içinde `AKTIF_MODEL`). Geri dönmek için `AKTIF_MODEL = "hukuki_model_e3"`. E3, insan değerlendirmesi v3'te üç hedeften yalnız dil geçti: anlamı bozulan çıktı %20 (hedef en çok %10), sadelik 2,50/5 (en az 3), dil 2,58/3 (en az 2,5). Bu ölçümden sonra koruma kuralları sıkılaştırıldı; yeni hâli insanlarla ölçülmedi.
- **İlk E5 eğitildi** (mT5-base, `deney_v10`, kimlik `b3e142ceb052`; Drive `hukuki_model_e5_hizli`, sha256 `1153ba85…`). Kalite eşiklerini geçmedi, etkin değil. **Son E5 eğitildi** (VBART-Large, ticari olmayan lisans; paket `data/processed/e5_aday/e5_son`, Drive `hukuki_model_e5_son`, sha256 `5eb31c5e…`). İnsan testi v2 ham SARI 50,22 (E3 47,56; fark aralığı -0,46 ile 5,79). v4 kör testinde kritik %2,2 (E3 %11,7), NLI riski %7,3 (E3 %20,4). Yapay zekânın kör okumasında 50 cümlede 29'a 7 daha iyi. İnsan değerlendirmesi yok, kullanıcı kararıyla etkin.
- **Uygulama 4 aday üretir** (`aday_sayisi=4`); ilk aday reddedilirse kuralları ve sıkı NLI şartını (gerektirme ≥ 0,60, çelişki ≤ 0,05) geçen sıradaki aday kullanılır, yoksa özgün cümle kalır. Geçen adayları okunabilirlik ve NLI puanıyla yeniden sıralama denendi ve bırakıldı: otomatik ölçüler yükseldi, kör okumada ise 28 tercihin 21'inde ilk aday daha iyiydi.
- Yeni kör test `test_modern_kaynak_v4.csv` (137 cümle) donduruldu. Eğitim veya kural seçimine katma.
- Gece çalışması Git kaydı `0d38c49`, ikinci incelemenin kod ve paket kaydı `85fb031`, 39. aşama eğitim verisi ve kurallar `8ca1f68`, 40. aşama veri ve paket kaydı `961bf22`, 41. aşama `1f4a72d`. 53 bulgunun uygulanan ve açık kısımları değişiklik defterinin 37–41. aşamalarında.
- E1/E3 v3 adaylarının geriye dönük incelemesinde 41 ağır hatadan 7'sini ret veya NLI, 8'ini tüm sinyaller yakaladı. 97 tam puanlı adayın 8'inde de sinyal vardı. Bu veriyi tekrar bağımsız test olarak kullanma.
- Eski iki eğitim dosyasının 36 ve 51 satırı bugün korunan metin veya maddelerle örtüşüyor. Bu dosyaları olduğu gibi yeni eğitime katma. Güncel E5 paketinin üç karşılaştırmasında da çakışma sıfır.

## 2. Tamamlanan işler ve değiştirilen dosyalar

### Deneyler (E0–E4), sonuçlar

| Model | Veri | insan v1 SARI | sayı % | olumsuz değişen | eski_yeni v1 temiz SARI | insan v2 SARI | eski_yeni v2 temiz SARI |
|---|---|---|---|---|---|---|---|
| E0 `hukuki_model_v3` | eski tur | 35,24 | 87,5 | 5 | 59,81 | 30,89 | 35,41 |
| E1 | yalnız sentetik | 41,40 | 98,4 | 4 | 38,48 | 46,82 | 34,20 |
| E2 | + eski→yeni `modernleştir:` %30 | 42,82 | 97,7 | 3 | 43,75 | 46,70 | 35,08 |
| E3 (aktif) | + eski→yeni `sadeleştir:`, sayı/olumsuzluk süzgeci, %30 | 42,06 | 99,2 | 1 | 46,80 | 47,56 | 36,06 |
| E4 | E3 + `egitim_gercek_v2.csv` (1.253 çift, sınırsız) | 43,38 | 96,1 | 1 | 50,14 | 46,43 | 35,46 |

- Hiçbir deney kurala göre kazanmadı. E3, kullanıcı kararıyla **kayıtlı sapma** olarak aktif. E4 ön kayıtlı kuralda kaldı (eski_yeni_v2 temiz ≥ E3+3 tutmadı). Modeller Drive'da: `hukuki_sadelestirme/hukuki_model_e1..e4`.

### Dosyalar (E0-E4 dönemi, 2026-12-17 itibarıyla)

Bu liste o günün kaydıdır. Sonradan değişenler: kurallar `scripts/`'ten `src/`'ye taşındı (`src/sade_filtreler.py`; `scripts/sade_filtreler.py` yalnız köprü), `AKTIF_MODEL` `src/model.py` içinde, `app.py` baştan düzenlendi, `hukuki_model_v3` klasörü bu bilgisayarda yok (Drive'da).

- `notebooks/colab_egitim_sade_v2.py` / `.ipynb`: eğitim defteri. `DENEY` ∈ E1–E4; `ESKI_YENI_ORANI` (E4: None = sınırsız), `ESKI_YENI_DOSYA`, `ESKI_YENI_ONEK`, `ESKI_YENI_SUZ`; iki yönlü `olumsuzluk_degisen` ölçüsü; v2 testleri SHA ile yüklenir; hücre 9 tahmin önbelleği cümle düzeyinde (`test_tahminleri_<model>.csv`, yalnız yeni cümleler üretilir); E4 kural bloğu. Drive kopyaları: `Colab Notebooks/colab_egitim_sade_v2_e3.ipynb`, `colab_egitim_sade_v2_e4.ipynb`. `.py` → `.ipynb` dönüşümü scratchpad'deki `py2nb.py` ile yapılıyordu (geçici; gerekirse yeniden yazılmalı).
- `app.py`: `AKTIF_MODEL = "hukuki_model_e3"`; model seçenekleri `MODEL_EGITILMIS` / `MODEL_SOZLUK` / `MODEL_OZEL` (eğitilmemiş `google/mt5-small` kaldırıldı); sıcaklık/uzunluk/ışın kaydırıcıları kaldırıldı (sabit 256/4); metin kutusu yalnız `TEXT_KEY="main_legal_text_area"` durumunu kullanır, örnek/Temizle `on_click=_metni_ayarla` geri çağrısıyla (eski hata: kutu güncellenmiyordu); dosya yalnız ilk yüklemede okunur (`file_id`); `eski_terim_vurgula` (çıktıda kalan ağır terimler altı çizili + ipucu); `sozcuk_farki_html` + "Cümle cümle karşılaştırma" bölümü; anlam uyarıları; örnekler modern kanun maddeleri (TBK 49, TBK 315, TMK 166, TCK 25) + "eski dil (model burada zayıf)"; `use_container_width` → `width="stretch"`.
- `src/model.py`: `_generation_kwargs` sabit tekrar yasaklarını bırakıp modelin `generation_config`'ini kullanır; `anlam_denetimi(kaynak, cikti)` (sayı ya da olumsuzluk değişirse çıktı reddedilir, kaynak cümle kalır); `dusen_ifadeler(kaynak, cikti, en_az=3)` (≥3 sözcük karşılıksız silinirse uyarı); `HybridSimplifier.simplify` artık `sentence_details` döndürür (`status`: sade/ayni/korundu/sozluk, `reason`, `dropped`, `model_output`). `scripts/sade_filtreler.py`'yi `sys.path` ile içe aktarır.
- `scripts/sade_veri_hazirla.py`: `--egitim-cikti` seçeneği (yalnız eğitim kümesini yazar, üzerine yazmaz). `egitim_gercek_v2.csv` şu komutla üretildi: `--max-kopya 1.0 --kanun-ust-siniri 0 --egitim-cikti data/processed/egitim_gercek_v2.csv` (1.466 çift).
- `scripts/modern_cumle_havuzu.py`: aday çıkarma `aday_cumleler(...)` fonksiyonuna taşındı.
- `scripts/insan_test_v2.py` (yeni): insan testi v2 kaynak seçimi ve `--dondur`.
- `scripts/eski_yeni_test_v2.py` (yeni): 551/554/556 sayılı KHK (1995) → 6769 sayılı SMK hizalaması.
- `data/processed/`: `egitim_gercek_v2.csv`; `test_eski_yeni_v2.csv` (443 çift, temiz 295, SHA `6fc4c077e8d1a35a…`); `test_modern_kaynak_v2.csv`; `test_modern_insan_v2_taslak.csv` (kullanıcı incelemesi: E 99, D 25, H 4); `test_modern_insan_v2.csv` (124 çift, SHA `c5982969e56a5f83…`); `surumler/v1_e1_e2_e3/` (E1–E3 verisinin anlık kopyası + `MANIFEST.json`; Drive'da da var).
- `data/external/kanunlar/551.txt, 554.txt, 556.txt`: WIPO Lex'ten (kullanıcı onayıyla) indirildi.
- Testler (yeni/eklenen): `tests/test_insan_test_v2.py`, `tests/test_eski_yeni_test_v2.py`, `tests/test_temel.py` (anlam denetimi ve düşen ifade testleri).
- `spec.md` S20 ve S38: tüm sonuçlar, ön kayıtlar ve kararlar.

### Güncel yapı (2026-12-22)

- `src/`: `preprocessor` (onarma, cümle bölme, belge okuma), `model` (üretim, `HybridSimplifier`), koruma katmanları `anlam_koruma`, `uretim_koruma`, `sade_filtreler`, `son_koruma`, `alternatif`, `nli`; `metrics` (tek Ateşman hesabı), `dictionary_helper`, `altin_ciftler`.
- `scripts/modeli_degerlendir.py` (etkin modeli ölçer), `inceleme_listeleri.py` (hukukçu listeleri), `e5_paketle.py` (E5 paketi), `korunan_testler.py` (test sızıntısı engeli), `guvenli_yaz.py` (üzerine yazma engeli).
- `arsiv/e5/`: bitmiş E5 aşamalarının betikleri, 2026-12-21 kuralları ve testleri; değiştirilmez. `arsiv/defterler/`: eski Colab defterleri.

## 3. Alınan kararlar (yeniden tartışma)

- **(2026-12-22'de son E5 ile değişti) E3 aktif, kayıtlı sapma.** Düzeltilmiş S20'nin kalan üç koşulunu E1 ve E3 geçiyor; sadelik kuralıyla E1 seçilirdi. Kullanıcı E3'ü seçti (sayı %99,2, olumsuz değişen 1). v2'de de E3 ≥ E1.
- **"eski_yeni temiz SARI ≥ 50" kazanan koşulu kaldırıldı**; eski→yeni testleri yalnız bilgi amaçlı. Gerekçe: v2'de E0 dahil tüm modeller birbirine 2 puan yakın; E0'ın v1 avantajı ve E4'ün v1'de 50'yi geçmesi TTK (6762→6102) eğitim verisiyle test örtüşmesinden geliyor; kanun değişikliği referansı sadeleştirmeden fazlasını değiştiriyor.
- **S20 olumsuzluk ölçüsü iki yönlü** (`olumsuzluk_degisen`: eklenen + silinen). Eski ölçü yalnız ekleneni sayıyor ve yanlış pozitif veriyordu.
- **v2 test setleri** oluşturuldu çünkü insan v1 testi üç kez kullanılmıştı. v2 insan testi tüm paralel yeni-kanun maddelerini ve tüm sentetik sürümlerin maddelerini dışlar. eski_yeni v2 (1995 dili) v1 (1926 dili) ile doğrudan kıyaslanmaz.
- **Üretim ayarları**: ışın 4, tekrar yasakları kapalı, repetition_penalty 1,0 (alt sözcük yasakları hukuk kalıplarını bozuyordu). Arayüz modelin `generation_config`'ini kullanır.
- **Önek**: modern sentetik ve (E3/E4) eski→yeni çiftleri `sadeleştir: `; arayüz de aynı öneki kullanır.
- **Arayüzde anlam güvenliği**: sayı/olumsuzluk değişen cümle çıktısı kullanılmaz (geri dönüş); ≥3 sözcük düşmesi yalnız uyarı (insan testinde E3 tahminlerinin %4'ünde tetikleniyor, yakaladıkları gerçek kayıp).
- **Hakem zinciri** (2026-12-13 uygulandı): kurallar + Gemma liste hakemi + çerçeve hakemi (harici çiftlerde G2&G3 / G3 / G4 GPT / G5 Claude; ayrıntı S38). Dış üretimden 2.696/3.450 kabul. `sentetik_modern_sade_v3_ek.csv` tabanı kalite denetiminden kaldığı için eklenmedi.

## 4. Bilinen sorunlar ve kısıtlar

- Model Osmanlıca ağırlıklı eski metinlerde ve mahkeme kararlarında zayıf: eski sözcükleri bırakıyor, bazen anlamı bozuyor. Yalnız yeni veriyle yeniden eğitim düzeltir.
- Kurallar ve NLI her anlam hatasını yakalamaz; uyarı çıkmaması doğruluk kanıtı değildir. NLI doğru cümlelerde de uyarabilir ("ispat yükü altındadır" → "kanıtlamak zorundadır").
- Kurallar doğru sadeleştirmelerin bir bölümünü de reddeder; bilinen örnek: "ödemekten kaçındı" → "ödemedi" (bilerek bırakıldı).
- CPU'da cümle başına 2-6 sn.
- `dusen_ifadeler` insan referanslarında da %7 tetikleniyor (uyarı, ret değil).
- **Kısıtlar:**
  - `kalite_denetimi.csv` ve `kalite_denetimi_v3.csv` asla üzerine yazılmaz.
  - Hakem zinciri ayrılmış seti (`hakem_etiketli.csv`, `bolum == "ayrilmis"`, 199 çift) yalnız bir kez ölçülür; hiçbir ayarda kullanılmaz.
  - `scripts/dis_hakem_kaydet.py` içindeki `rapor` ve `onayla` yalnız kullanıcı tarafından çalıştırılır.
  - Hakem ajanları etiket dosyalarını, diğer geçişlerin CSV'lerini ve `.scratch/` klasörünü okumaz.
  - Dış kaynaktan indirme, OAuth ve Drive izin pencereleri için kullanıcı onayı gerekir.
  - Kullanıcının kişisel bilgileri dış servislere gönderilmez.
  - Git deposu 2026-12-22'de açıldı (`main`, yalnız yerel). Model ağırlıkları ve büyük ham veriler `.gitignore` içindedir. Commit ve push yalnız kullanıcı isterse.
- Güncel ve arşiv testleri aynı süreçte çalıştırılmaz (aynı modül adları, farklı sürümler).

## 5. Sıradaki adımlar

40. aşama yapay zekâ incelemesi tamamlandı. 141 satırdaki kararlar, gerekçeler, puanlar ve kapsam sınırları `data/processed/e5_aday/inceleme_40` içinde. 65 yeni düzeltme, 74 koruma ve iki V8 düzeltmesi var. `python -X utf8 scripts/e5_inceleme_40.py --nli` son denetimi tekrarlar. CMK geçici hükümlerin 333 etiketi altında birleşmesini ayrıca incele. Güncel 436 hedefte yalnız doğrulama 297 değişti. Eski çıktıları da aynı hedefle yeniden puanla.

1. **Önce insan denetimi.** `data/processed/inceleme_listeleri/hukukcu_listesi.csv` içinde 201 satır var. Öncelikli 41 satırın 17'si altın çift, 15'i eğitim çifti, 7'si sözlük, biri doğrulama 297, biri insan testi v2. İnsan kararlarını özgün veriden ayrı sakla.
2. **Tek hakem örneği.** Aynı klasörde `tek_hakem_ornek.csv` içindeki 100 satırı elle değerlendir. Sonra `python scripts/inceleme_listeleri.py --rapor` ile örneğin bütünlüğünü, gözlenen hata oranını ve güven aralığını kontrol et. Bu form özgün G5 çiftlerini ölçer. Son metinleri ayrıca `inceleme_40/ikinci_okuma_oncelik.csv` ve `inceleme_40/ikinci_okuma_tek_hakem.csv` üzerinden puanlat. Bu puanları özgün oranla birleştirme. M1793 ve M1900 V8'de düzeltildi. G5'te 24 yeni içerik veya terim düzeltmesi, 10 dil düzeltmesi var. İnsan puanlarından önce tüm G5 grubu hakkında karar verme.
   V9'daki 51 kritik uyarı 41. aşamada tek tek incelendi. 2 anlam kaybı, 10 belirsizlik ve 39 eşdeğer kararının gerekçeleri `inceleme_41/kararlar.csv` içinde. V10'un son metinleri için `inceleme_41/ikinci_okuma.csv` kopyasını kullan. 23 eşdeğerlik kararı hâlâ otomatik uyarı veriyor. Öncelikle bu kararlar ve iki eksiltme hukukçu tarafından doğrulanmalı. İlk formu değiştirme. `python -X utf8 scripts/e5_inceleme_41.py --nli` karşılaştırmayı tekrarlar.
3. **Pilot ve tam eğitim.** `python -X utf8 scripts/e5_paketle.py --denetle` ve ayrı eğitim ortamında `python -X utf8 scripts/e5_paket_kuru.py` çalıştır. `deney_v10/BASLA.txt` tam eğitim paketine aittir. 7. kod hücresinde varsayılan 8 tur var. Kısa pilot için ayrı deney dizini ve defter kopyası kullan. Önce 300 modern çiftte ilk üretim ve korumalı sonuçları ayrı karşılaştır. 136 eski-yeni çifti yalnız izle. Yeni insan testi yapılmadan etkin modeli değiştirme.
4. (İsteğe bağlı) Hakem zincirinin ayrılmış sette tek seferlik ölçümü. Önce hangi çerçeve hakeminin ölçüleceğine kullanıcıyla karar ver; sonucu spec S38'e yaz.
5. Kullanıcı arayüzde hatalı çıktı bildirirse önce `tests/` içine örneği ekle, sonra `src/` kurallarını düzelt. Kural değişince `python scripts/e5_paketle.py --denetle` çalıştır.
6. Proje lisansı seçimi ve ilgisiz büyük dosyaların taşınması (`docs/AYRINTILAR.md` "Lisanslar"; `INCELEME_BULGULARI.txt` 49. madde).

## 6. Komutlar ve ortam

- Windows 11, Git Bash + PowerShell, Python 3.11. Proje kökü: `C:\Users\Casper\Desktop\Yazılım\Projeler\NLP-HUKUKİ DİL SADELEŞTİRME`.
- Arayüz: `streamlit run app.py` (Streamlit 1.54).
- Testler: `python -m pytest -q` (661 geçti, 2026-12-22) ve ayrı süreçte `python -X utf8 -m pytest arsiv/e5/tests -q` (256 geçti).
- Model yükleme denemesi: `python -c "from src.model import LegalTextSimplifier; m=LegalTextSimplifier('hukuki_model_e5_son', device='cpu'); print(m.is_loaded)"`.
- Arayüz otomatik testi: `streamlit.testing.v1.AppTest.from_file("app.py", default_timeout=600)`.
- İnsan testi v2 dondurma (yapıldı, üzerine yazmaz): `python scripts/insan_test_v2.py --dondur`.
- Google Drive yerelde `G:/Drive'ım/` olarak bağlı; Colab verisi `hukuki_sadelestirme/`, defterler `Colab Notebooks/`.
- Colab: A100/GPU, `DRIVE_DIR=/content/drive/MyDrive/hukuki_sadelestirme`; E1-E4'te tokenizer Drive'daki `hukuki_model_v3/tokenizer.json`'dan yüklendi (protobuf/sentencepiece uyumsuzluğu nedeniyle).
- Windows'ta Türkçe çıktı için `PYTHONIOENCODING=utf-8`.
