# HANDOFF — Hukuki Dil Sadeleştirme (2026-12-17)

Yanıtlar Türkçe ve kısa (kullanıcı tercihi). Ayrıntılı kayıt: `.scratch/modern-sadelestirme-deneyi/spec.md` (S38 = günlük; S20 = kazanan kuralı; bölüm 4 = uygulama sırası). Bu dosya özettir; çelişkide spec geçerlidir.

## 1. Proje amacı ve mevcut durum

- Amaç: Türkçe hukuki metni (özellikle günümüz kanun dili) mT5-base ile sade Türkçeye çevirmek; Streamlit arayüzü `app.py`.
- Eğitim verisi: sentetik modern→sade çiftleri (hakem zinciriyle süzülmüş, `data/processed/sentetik_modern_sade.csv`, 2.695 çift) + gerçek eski→yeni kanun çiftleri.
- **Durum: deney turu kapandı, proje şimdilik bitti.** Aktif model `hukuki_model_e3` (proje kökünde; `app.py` içinde `AKTIF_MODEL`). Arayüz düzeltildi ve test edildi.
- Açık kalan tek iş isteğe bağlı: hakem zincirinin ayrılmış setle tek seferlik ölçümü (bkz. 5).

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

### Dosyalar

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

## 3. Alınan kararlar (yeniden tartışma)

- **E3 aktif, kayıtlı sapma.** Düzeltilmiş S20'nin kalan üç koşulunu E1 ve E3 geçiyor; sadelik kuralıyla E1 seçilirdi. Kullanıcı E3'ü seçti (sayı %99,2, olumsuz değişen 1). v2'de de E3 ≥ E1.
- **"eski_yeni temiz SARI ≥ 50" kazanan koşulu kaldırıldı**; eski→yeni testleri yalnız bilgi amaçlı. Gerekçe: v2'de E0 dahil tüm modeller birbirine 2 puan yakın; E0'ın v1 avantajı ve E4'ün v1'de 50'yi geçmesi TTK (6762→6102) eğitim verisiyle test örtüşmesinden geliyor; kanun değişikliği referansı sadeleştirmeden fazlasını değiştiriyor.
- **S20 olumsuzluk ölçüsü iki yönlü** (`olumsuzluk_degisen`: eklenen + silinen). Eski ölçü yalnız ekleneni sayıyor ve yanlış pozitif veriyordu.
- **v2 test setleri** oluşturuldu çünkü insan v1 testi üç kez kullanılmıştı. v2 insan testi tüm paralel yeni-kanun maddelerini ve tüm sentetik sürümlerin maddelerini dışlar. eski_yeni v2 (1995 dili) v1 (1926 dili) ile doğrudan kıyaslanmaz.
- **Üretim ayarları**: ışın 4, tekrar yasakları kapalı, repetition_penalty 1,0 (alt sözcük yasakları hukuk kalıplarını bozuyordu). Arayüz modelin `generation_config`'ini kullanır.
- **Önek**: modern sentetik ve (E3/E4) eski→yeni çiftleri `sadeleştir: `; arayüz de aynı öneki kullanır.
- **Arayüzde anlam güvenliği**: sayı/olumsuzluk değişen cümle çıktısı kullanılmaz (geri dönüş); ≥3 sözcük düşmesi yalnız uyarı (insan testinde E3 tahminlerinin %4'ünde tetikleniyor, yakaladıkları gerçek kayıp).
- **Hakem zinciri** (2026-12-13 uygulandı): kurallar + Gemma liste hakemi + çerçeve hakemi (harici çiftlerde G2&G3 / G3 / G4 GPT / G5 Claude; ayrıntı S38). Dış üretimden 2.696/3.450 kabul. `sentetik_modern_sade_v3_ek.csv` tabanı kalite denetiminden kaldığı için eklenmedi.

## 4. Bilinen sorunlar ve kısıtlar

- Model Osmanlıca ağırlıklı eski metinlerde ve mahkeme kararlarında zayıf: eski sözcükleri bırakıyor, bazen anlamı bozuyor. Yalnız yeni veriyle yeniden eğitim düzeltir.
- Tek sözcüklük anlam hataları hiçbir denetimde yakalanmıyor ("kurulduğu tarihte" → "kurulduktan sonra", "İlk" → "İkinci"). Kullanıcı yalnız karşılaştırma bölümünde görebilir.
- CPU'da paragraf başına 5–15 sn.
- `dusen_ifadeler` insan referanslarında da %7 tetikleniyor (uyarı, ret değil).
- **Kısıtlar:**
  - `kalite_denetimi.csv` ve `kalite_denetimi_v3.csv` asla üzerine yazılmaz.
  - Hakem zinciri ayrılmış seti (`hakem_etiketli.csv`, `bolum == "ayrilmis"`, 199 çift) yalnız bir kez ölçülür; hiçbir ayarda kullanılmaz.
  - `scripts/dis_hakem_kaydet.py` içindeki `rapor` ve `onayla` yalnız kullanıcı tarafından çalıştırılır.
  - Hakem ajanları etiket dosyalarını, diğer geçişlerin CSV'lerini ve `.scratch/` klasörünü okumaz.
  - Dış kaynaktan indirme, OAuth ve Drive izin pencereleri için kullanıcı onayı gerekir.
  - Kullanıcının kişisel bilgileri dış servislere gönderilmez.
  - Git deposu değil; commit yok.
- Repo kökünden `pytest` çalıştırma: `_yedek_20261117/` içindeki test dosyası ad çakışması yapar; `pytest tests` kullan.

## 5. Sıradaki adımlar

1. (İsteğe bağlı, rapor/tez için) Hakem zincirinin ayrılmış sette ölçümü. Altyapı yok. Önce hangi çerçeve hakeminin ölçüleceğine kullanıcıyla karar ver; sonra 199 çift için Gemma liste hakemi (Colab, `colab_hakem_ayar` benzeri ama ayrılmış bölüm) ve çerçeve hakemi oylaması (`dis_hakem_kaydet.py` benzeri, kullanıcı çalıştırır). Sonucu S38'e yaz.
2. Kullanıcı arayüzde hatalı çıktı bildirirse: `src/model.py` denetimleri ve `app.py` gösterimiyle sınırlı kal; model davranışı yalnız yeniden eğitimle değişir.
3. İleride model iyileştirme: eski dil için daha çok ve çeşitli eski→yeni verisi (TTK dışı); yeni deney yine spec S38'de ön kayıtla, v2 testleriyle.

## 6. Komutlar ve ortam

- Windows 11, Git Bash + PowerShell, Python 3.11. Proje kökü: `C:\Users\Casper\Desktop\Yazılım\Projeler\NLP-HUKUKİ DİL SADELEŞTİRME`.
- Arayüz: `streamlit run app.py` (Streamlit 1.54).
- Testler: `python -m pytest -q tests` (son durum 212 geçti).
- Model yükleme denemesi: `python -c "from src.model import LegalTextSimplifier; m=LegalTextSimplifier('hukuki_model_e3', device='cpu'); print(m.is_loaded)"`.
- Arayüz otomatik testi: `streamlit.testing.v1.AppTest.from_file("app.py", default_timeout=600)`.
- İnsan testi v2 dondurma (yapıldı, üzerine yazmaz): `python scripts/insan_test_v2.py --dondur`.
- Google Drive yerelde `G:/Drive'ım/` olarak bağlı; Colab verisi `hukuki_sadelestirme/`, defterler `Colab Notebooks/`.
- Colab: A100/GPU, `DRIVE_DIR=/content/drive/MyDrive/hukuki_sadelestirme`; tokenizer `hukuki_model_v3/tokenizer.json`'dan yüklenir (protobuf/sentencepiece uyumsuzluğu nedeniyle).
- Windows'ta Türkçe çıktı için `PYTHONIOENCODING=utf-8`.
