# Spec: Modern kanun dili → sade Türkçe deneyi (E0/E1/E2)

Tarih: 2026-11-22
Durum: Uygulandı ve kapandı. E0-E4 denendi, `hukuki_model_e3` kullanıcı kararıyla seçildi (S20, S38). İnsan değerlendirmesi v3 yapıldı (S39): E3 üç hedeften yalnız dil hedefini geçti. E5 çalışması `DEGISIKLIK_NOTLARI.txt` içindedir. Aşağıdaki metin tarihsel kayıttır.

## 1. Sorun

`hukuki_model_v3` (google/mt5-base, 582M) asıl hedef olan modern kanun dili → sade Türkçe görevinde başarısız:

| Test | SARI | Kopya | Referans kopya |
|---|---|---|---|
| altin_modern (n=17) | 25.10 | %95.7 | %37.8 |
| eski_yeni_kanun (n=213) | 57.29 | %77.9 | %62.0 |

Altın sette SARI bileşenleri `add=0.4 keep=18.8 del=56.1`: model referanstaki yeni kelimeleri neredeyse hiç üretmiyor. 17 çıktının 4'ü kaynağın birebir kopyası.

## 2. Teşhis (kanıtlarla)

Feedback loop: kayıtlı `model_cıktı/test_tahminleri_v3.csv` üzerinde, `notebooks/colab_egitim_sade_v2.py` Hücre 6 metrikleriyle birebir aynı hesap. Yukarıdaki sayıları tam olarak yeniden üretiyor.

**H1 – Görev uyuşmazlığı (ana neden).** Eğitim sinyali sadeleştirme değil, modernizasyon.
- Eğitim hedefleri kaynaktan daha zor okunuyor: Ateşman 30.2 → 28.8. Altın hedeflerde 26.5 → 43.9 (+17.4).
- Eğitim hedeflerinde kopya oranı %55.5 ve uzunluk oranı 1.01. Altında bu değerler %37.8 ve 0.84.
- Eğitimde modern→sade çift sayısı 0. v3 eğitiminde sentetik veri kullanılmadı (`egitim_bilgisi.json` içinde `SENTETIK_*` anahtarı yok).
- Doğrulama setinin %100'ü eski_yeni. Model seçimi hedef görevi hiç görmüyor.
- Eğitimin %62'si (1227/1974) 6762→6102 TTK çiftlerinden geliyor.

**H2 – Overfit ve gürültülü model seçimi.**
- Eğitimde 1362 benzersiz çift var; 612 satır ağırlıklandırma yüzünden tekrar ediyor.
- Ayarlar: LR 5e-4 (Adafactor), `weight_decay=0`, `dropout_rate=0.1`, 15 epoch.
- Epoch 6–14 arasında doğrulama SARI'si 60.4–61.8 bandında kaldı. n=137 için 95% CI ±2.85, yani "en iyi epoch 11" seçimi gürültü.
- Val loss epoch 4'ten (1.25) sonra 1.82'ye çıktı.
- Train loss'un val loss'tan yüksek olmasının nedeni: eğitimin %29'u (800 çift) Yargıtay özet görevi ve bu görev val'de yok.

**H3 – `encoder_no_repeat_ngram_size` alt-kelime token'ı üzerinde çalışıyor.**
- Oran 2.22 token/kelime. n=6 yaklaşık 2.7 kelimelik bir diziyi yasaklıyor.
- Hukuk metnindeki sabit ifadeleri kırmaya zorluyor; en ucuz sapma olumsuzluk eki oluyor. Olumsuzluk eklenen çıktı sayısı 7'den 15'e çıktı.

**H4 – Testte sayı gürültüsü (küçük etki).**
- eski_yeni testinde 39/213 çiftte sayılar değişmiş. SARI temiz çiftlerde 58.2, bu çiftlerde 53.3.
- Altın setteki 5 uyuşmazlık yanlış pozitif (sözcük/rakam yazım farkı).

**H5 – Değerlendirme ile üretim arasında uyuşmazlık ve kopya tabanı.**
- Doğrulamada `num_beams=2` var, ceza yok.
- Test ve uygulamada `num_beams=4`, `no_repeat_ngram_size=3` ve `repetition_penalty=1.15` var.
- `generate_sentencewise` çıktı kaynağın %35'inden kısaysa kaynağı aynen döndürüyor.

## 3. Kararlar

### Hedef
- **S1:** Birincil metrik, insan test setinde modern→sade SARI ve Ateşman kazancı. eski_yeni SARI ve anlam koruması (sayı, olumsuzluk, BERTScore-kaynak) yalnızca eşik olarak izlenir.

### Veri
- **S2:** Ana eğitim verisi sentetik modern→sade çiftler. Colab A100'de `colab_sentetik_veri_uret.py` ile üretilir.
- **S4:** eski→yeni çiftler `modernleştir: ` ön ekiyle yardımcı görev olarak kalır. Oranları sentetik verinin en fazla %30'u. 6762→6102 TTK çiftlerine 300 üst sınırı uygulanır.
- **S5:** 800 Yargıtay özet çifti bu deneyden çıkarılır. Sonraki bir turda ablation olarak denenir.
- **S12:** `sade_veri_hazirla.py --agirlik-tekrar 1` (tekrar yok).
- **S15:** Eğitim verisi `google/gemma-4-26B-A4B-it` ile üretilir. Test taslağı `Qwen/Qwen3-14B` ile üretilir.

### Sentetik filtreler (S13, S24, S25 ile güncellendi)

| Kural | Eski | Yeni |
|---|---|---|
| Kopya oranı | ≤ 0.85 | ≤ 0.70. Atıf token'ları (rakamlar, `madde`, `fıkra`, `bent`, `inci/üncü` gibi sıra ekleri, `(a)`) hesaba katılmaz |
| Ateşman kazancı | ≥ +2 | ≥ +3 |
| Uzunluk oranı | 0.6–1.6 | 0.5–1.4 |
| Sayı | birebir | birebir |
| Olumsuzluk | birebir | birebir. Regex'e `madan\|meden\|mamış\|memiş\|m[ıiuü]yor` eklenir |
| LLM hakem | var | var |

- Olumsuzluk regex güncellemesi eğitim defterindeki `olumsuzluk_eklenen` metriğine de uygulanır (`colab_egitim_sade_v2.py` Hücre 10).
- Kabul edilen eğitim çifti 2.500'ün altında kalırsa `ADAY_SAYISI` 2'den 4'e çıkarılır.

### Few-shot istem (S14, S17, S22, S23)
Mevcut 4 örnek değişmeden kalır. Şu 4 örnek eklenir, toplam 8 olur:

1. **6098 md.341**
   - Kaynak: "Kiracı, konut ve çatılı işyeri kiralarında, sözleşmede aksi öngörülmemişse veya aksine yerel âdet yoksa, ısıtma, aydınlatma ve su gibi kullanma giderlerine katlanmakla yükümlüdür."
   - Sade: "Sözleşmede aksi yazmıyorsa veya yerel bir alışkanlık yoksa, ev ve kapalı işyeri kiralarında ısınma, aydınlatma ve su gibi giderleri kiracı öder."
2. **6502 md.61**
   - Kaynak: "Tüketiciyi aldatıcı veya onun tecrübe ve bilgi noksanlıklarını istismar edici, can ve mal güvenliğini tehlikeye düşürücü, şiddet hareketlerini ve suç işlemeyi özendirici, kamu sağlığını bozucu, hastaları, yaşlıları, çocukları ve engellileri istismar edici ticari reklam yapılamaz."
   - Sade: "Tüketiciyi aldatan, bilgi ve tecrübe eksikliğinden yararlanan, can ve mal güvenliğini tehlikeye atan, şiddeti ve suç işlemeyi özendiren, kamu sağlığını bozan ya da hastaları, yaşlıları, çocukları ve engellileri sömüren ticari reklamlar yapılamaz."
3. **5237 md.206**
   - Kaynak: "Bir resmi belgeyi düzenlemek yetkisine sahip olan kamu görevlisine yalan beyanda bulunan kişi, üç aydan iki yıla kadar hapis veya adlî para cezası ile cezalandırılır."
   - Sade: "Resmi belge hazırlamaya yetkili kamu görevlisine yalan söyleyen kişiye üç aydan iki yıla kadar hapis veya adli para cezası verilir."
4. **5271 md.321**
   - Kaynak: "Yargılamanın yenilenmesi isteminde ileri sürülen iddialar, yeterli derecede doğrulanmaz veya 311 inci maddenin birinci fıkrasının (a) ve (b) bentleri ile 314 üncü maddesinin birinci fıkrasının (a) bendinde yazılı hâllerde işin durumuna göre bunların önce verilmiş olan hükme hiçbir etkisi olmadığı anlaşılırsa, yargılamanın yenilenmesi istemi esassız olması nedeniyle duruşma yapılmaksızın reddedilir."
   - Sade: "Yargılamanın yenilenmesi isteğinde ileri sürülen iddialar yeterince kanıtlanmazsa istek, esassız olduğu için duruşma yapılmadan reddedilir. 311 inci maddenin birinci fıkrasının (a) ve (b) bentleri ile 314 üncü maddenin birinci fıkrasının (a) bendindeki durumlarda, işin durumuna göre bunların önceki hükme hiçbir etkisi olmadığı anlaşılırsa da istek aynı şekilde reddedilir."

Kurallar:
- Few-shot kaynaklarının geldiği **maddelerin tamamı** havuzdan çıkarılır, yalnızca cümlenin kendisi değil. 6502 md.61'den havuzda 8 cümle var.
- 8 örneğin her biri, güncellenmiş filtrelerden (yukarıdaki tablo) geçmelidir.

### Değerlendirme setleri
- **S3, S18 – İnsan test seti `test_modern_insan.csv`:**
  1. Sentetik üretimden **önce**, havuzdan madde düzeyinde yaklaşık 130 kaynak cümle ayrılır. Dağılım 8 kanun × ~16 cümle, Ateşman'a göre tabakalı. Bu maddelerin tamamı havuzdan çıkar.
  2. Qwen3-14B taslak üretir. Kullanıcı düzeltir ve en az 100 çifti onaylar.
  3. Sonuç `data/processed/test_modern_insan.csv` dosyasına yazılır. SHA-256 özeti kaydedilir; eğitim defteri her çalışmada özeti doğrular. Dosya yeniden üretilmez; değişirse adı `v2` olur.
  4. 17 altın çift ayrı bir alt grup olarak teste dahil kalır.
- **S7:** eski_yeni testi iki şekilde raporlanır: "tam" (213 çift) ve "temiz" (sayısı değişen 39 çift hariç).
- **S8:** Doğrulama iki parçadan oluşur. `val_modern` sentetik verinin madde düzeyinde %10'u, en az 300 çift; model seçimi buna göre yapılır. `val_eski_yeni` mevcut 137 çift, yalnızca eşik olarak izlenir. İki parça `kaynak_turu` ile ayrılır.
- **S19 – Sentetik kalite denetimi:** Kabul edilen çiftlerden rastgele 150, hakemin reddettiği adaylardan 50 çift elle incelenir. Kabul edilenlerde anlam hatası oranı %5'i aşarsa veri eğitime girmez; istem veya hakem düzeltilir. Reddedilenlerde haksız ret oranı not edilir.

### Eğitim
- **S10:** Model `google/mt5-base`. mt5-large sonraki bir tura kalır.
- **S11:** Ayarlar:
  - `LEARNING_RATE=3e-4` (Adafactor)
  - `NUM_EPOCHS=8`
  - %5 warmup
  - `weight_decay=0.01`
  - `dropout_rate=0.1`
  - değerlendirme her yarım epoch'ta bir (`eval_strategy="steps"`)
- **S9:** `metric_for_best_model` bileşik "seçim skoru"dur. Skor, `val_modern` SARI'sı. Sayı koruma <%98 ise veya eklenen olumsuzluk kopya tabanından fazlaysa skor cezalandırılır. Early stopping bu skora göre: `patience=2`, `early_stopping_threshold=0.5`. Val loss loglanır ama seçimde kullanılmaz.

### Üretim (S6)
- `encoder_no_repeat_ngram_size` kalıcı olarak kapalı.
- Doğrulama, test ve `app.py` aynı üretim ayarlarını kullanır: tek bir `URETIM_AYARLARI` sözlüğü hem `Seq2SeqTrainingArguments`'a hem `generate()`'e verilir.
- `generate_sentencewise` içindeki "çıktı <%35 ise kaynağı döndür" fallback'i kaldırılır. Yerine çıktı işaretlenir ve işaretli çıktılar raporda sayılır.

### Deney matrisi (S16)
| Deney | Veri | Model klasörü |
|---|---|---|
| E0 | Mevcut v3. Yeniden eğitilmez, yalnızca yeni test setinde ölçülür | `hukuki_model_v3` |
| E1 | Yalnız sentetik | `hukuki_model_e1` |
| E2 | Sentetik + %30 `modernleştir:` | `hukuki_model_e2` |

Tüm deneylerde seed 42, aynı veri bölmesi ve aynı insan test seti kullanılır.

### Kazanan kuralı (S20)
Bir deneyin kazanan sayılması için şu koşulların hepsi sağlanmalı:
- İnsan test setinde SARI ≥ E0 + 5.
- Sayı koruma ≥ %98.
- Eklenen olumsuzluk ≤ E0.
- eski_yeni temiz SARI ≥ 50.

E1 ile E2'nin ikisi de kazanır ve SARI farkı 3'ten azsa E1 seçilir (daha basit veri).

**2026-12-14 değişikliği (S38, E4 sonucundan sonra):** "eski_yeni temiz SARI ≥ 50" koşulu kaldırıldı; eski→yeni testleri (v1, v2) bundan sonra yalnız bilgi amaçlı raporlanır. Gerekçe: v2 testinde E0 dahil tüm modeller birbirine 2 puan içinde; v1'deki farklar eğitim verisiyle testin TTK örtüşmesinden geliyor. Kanun değişikliği referansı sadeleştirmeden fazlasını değiştiriyor. Anlam korunması (sayı, olumsuzluk) eski→yeni testlerinde de izlenmeye devam eder.

### Uygulama (S21)
- `app.py`, v4→v3→v2 klasör taraması yerine tek bir `AKTIF_MODEL` ayarıyla adı verilen modeli yükler.
- `AKTIF_MODEL` yalnızca kazanan kuralını geçen modele çevrilir.

### İlk üretim turu sonucu ve düzeltme (2026-11-23)
- **Sürüm 2 sonucu:**
  - 6 aday × 4.248 cümle üretildi. Kabul edilen 1.258 çift: 1.125 eğitim, 133 doğrulama.
  - Kalite denetimi KALDI. Kabul edilenlerde 16/150 anlam hatası (%10,7; %95 GA ≈ %6,7–16,7).
  - Hakem reddinde 29/50 haksız ret (%58).
  - Hata türleri:
    - terim kayması 7 (intifa → kullanım, altsoy → çocuklar, işgören → çalışan)
    - özne/yön değişimi 5
    - kapsam sözcüğü düşmesi ya da ve → veya 4
- **S26 – Terim kuralı:** Günlük karşılığı anlamı değiştiren hukuk terimi aynen kalır. Parantez içi açıklama eklenmez.
  - Kuralla zorlanır: `sade_filtreler.terim_kaybi` / `kontrol` ret nedeni `terim`. Kaynakta geçip hedefte geçmeyen terim (intifa, işgören, muaccel, yeniden finansman, altsoy, üstsoy, zilyet, garame, ehliyet, hapis hakkı, istinaf) adayı reddeder.
  - Kalibrasyon setinde 13 çifti reddeder: 9 hatalı, 4 doğru (insanın doğru saydığı açıklayıcı karşılıklar; S26 gereği yine de ret). Sürüm 2 kabul edilen 1.258 çiftin 40'ını (%3,2) reddederdi.
- **S27 – Hakem:** Aynı model (Gemma) kullanılır, 6 maddelik kontrol listesi ve `KARAR: EVET/HAYIR` satırı ile. Karar satırı okunamazsa aday reddedilir.
  - Hakem önce `hakem_kalibrasyon.csv` (elle işaretli 200 çift: 37 hatalı, 163 doğru) üzerinde ölçülür.
  - Sürüm 2 tabanı: yakalama %57, haksız ret %18.
  - Sürüm 3 (2026-11-23): yakalama 23/37 (%62), haksız ret 23/163 (%14), okunamayan 6 (300 token'da kesildi; `HAKEM_MAX_TOKEN` 512 yapıldı). Aynı sette daha fazla ayar yapılmadı (sete aşırı uyum riski); üretime geçildi.
- İstem ve hakem `scripts/sade_ornekler.py` dosyasında. `ISTEM_SURUMU = 3`. Yeni veriyle kalite denetimi yeniden yapılır.
- Kopya eşiği 0,75'e çekilmedi. Hesap: sürüm 2 adaylarından yalnızca ≈429 yeni çift kazandırıyordu.

### Sürüm 3 üretimi ve hacim kararı (2026-11-23)

- Sonuç: 4.248 kaynak × 4 aday (Colab'da `ADAY_SAYISI` 4 çalışmış) = 16.992 aday. Kural filtresinden 2.729 geçti, hakem 180'ini reddetti. 1.074 çift (eğitim 963, doğrulama 111). Yerel kopyalar: `sentetik_modern_ham_v3.csv`, `sentetik_modern_sade_v3.csv`.
- Ret dökümü (ilk neden): kopya 10.446, okunabilirlik 1.866, olumsuzluk 1.244, sayı 328, terim 315. Tüm adayların medyan kopya oranı 0,76. Sürüm 3 istemi tutucu: model arkaik sözcüğü değiştirip gerisini kopyalıyor.
- **S28 – Kopya eşiği 0,80** (`MAX_KOPYA`). Sürüm 3 adaylarından ≈+781 kaynak (hakemden önce). Ateşman ≥ +3 şartı aynen kalır.
- **S29 – Ek havuz:** Kanun başına toplam 1.250 cümle. `modern_cumle_havuzu.py --ek-kanun-basina 1250` → `modern_cumle_havuzu_ek.csv` (2.753 cümle; ana havuz değişmez, d20b913cf348). Ek havuz ayrı parça klasörüne (`sentetik_parcalar_v3_ek`) 6 adayla üretilir. Ek havuz cümleleri daha kolay (ort. Ateşman 35,7; ana havuz 28,3), kabul oranı düşük olabilir.
- Tahmin: toplam ≈2.600–2.900 çift, eğitim ≈2.350–2.600. Yeni veriyle kalite denetimi (yeni dosya adıyla) yine şart.
- Gerçekleşen (2026-11-25): Ek havuz Colab'da üretilmedi (Drive'a yüklenmemiş/eski defter; yine 4 aday). Yalnız S28 etkisi: 1.806 çift (eğitim 1.628, doğrulama 178). Yerel kopya: `sentetik_modern_sade_v3_ek.csv` (adı yanıltıcı: ek havuz çifti içermez).

### İkinci kalite denetimi ve yeniden tasarım kararı (2026-11-25)

- `kalite_denetimi_v3.csv`: 1.806 çiftten 200 rastgele çift. **17 hata (%8,5; %95 GA %5,4–%13,2) → KALDI.**
  - Kopya ≤ 0,70: 7/91; > 0,70: 10/109. Cümle uzunluğu bantlarında %5–9. Eşik/uzunluk hatayı açıklamıyor.
  - Desenler: özne/yön/rol 6, terim/kapsam 7, kip/olumsuzluk 2, bozuk sözdizimi 2. Hepsi Gemma hakeminden geçti.
  - Etiket tutarsızlığı: 6098 md.110 için neredeyse aynı sade metin v2 denetiminde (kalibrasyon id 114) doğru, v3 denetiminde (id 19) hatalı işaretlendi. **Çözüldü (2026-11-25):** kullanıcı kararıyla id 114 de hatalı (alacaklının temerrüdü = ifayı kabul etmeme). `hakem_kalibrasyon.csv` artık 38 hatalı / 162 doğru (44e7ce7ef922; önceki sürüm scratchpad yedeğinde). Yukarıdaki sürüm 2/3 hakem oranları eski etiketle hesaplanmıştı.
- Kısıt güncellemesi: GPU, süre ve bütçe kısıtı yok. Hedef %5'i kıl payı geçmek değil, en yüksek nihai model kalitesi.

- **S30 – Üretici karşılaştırması (Aşama 1):** 3 aday üretici (ör. Qwen3-32B, Gemma 4 ailesinin en büyük yoğun modeli, 70B sınıfı bir model AWQ ile), aynı kural + hakem zinciri, 300 kaynak cümle (kanunlara dengeli). Her üreticinin kabul ettiği 100 çift kör işaretlenir (300 satır). Ölçüt: kabul edilenlerde hata oranı, sonra kabul oranı. Üretici "önce hüküm çerçevesini çözümle (kim, kime karşı, ne, kip, koşul, istisna, kapsam), sonra yaz" yaklaşımıyla çalışır (düşünme modu; çıktıya yalnız sade metin).
  - **Uygulama (2026-11-25):** `notebooks/colab_uretici_karsilastirma.py/.ipynb`. Üreticiler: Qwen2.5-72B-Instruct-AWQ, Qwen3-32B (FP8), Gemma 4 en büyük yoğun talimat modeli (Hugging Face listesinden otomatik; bulunamazsa 26B-A4B). ~300 kaynak (kanun başına 38, madde başına 1; işaretli maddeler hariç; 6502'de 31), kaynak başına 4 aday, sıcaklık 0,7. İstem sürümü 4: `sade_ornekler.URETICI_ISTEMI` (sürüm 3 kurallarına kip, olumsuzluğun konumu, rol örnekleri, genel ifade/birleşik koşul ve dilbilgisi kuralları eklendi) + 8 örneğin `ORNEK_COZUMLEMELERI`; cevap `ÇÖZÜMLEME:` + `SADE:`, `sade_ayikla` yalnız sade metni alır. Her model `scripts/vllm_uret.py` ile ayrı süreçte çalışır (GPU belleği boşalır); çağrı sonuçları girdi özetli adla Drive `asama1/` altında önbelleklenir. Çıktı: `kalite_denetimi_uretici.csv` + anahtar (üretici gizli; her üreticiden 100 kabul çifti, kaynaklar ortak rastgele sırayla seçilir). Değerlendirme: `kalite_denetimi.py degerlendir --etiket uretici` (üretici başına hata ve Wilson aralığı).
- **S31 – Hakem mimarisi:** Üreticiden farklı model ailesi. Hakem 1: A ve B için ayrı ayrı yapılandırılmış hüküm çerçevesi (özne, karşı taraf, kip, olumsuzluğun neye ait olduğu, koşullar, istisnalar, kapsam sözcükleri, terimler) çıkarıp alan alan karşılaştırır. Hakem 2: 6 maddelik kontrol listesi (S27). Kabul = iki hakem de EVET. Haksız ret yalnız hacim kaybıdır; hacim artık kısıt değil.
  - Uygulama (Aşama 1): çerçeve hakemi = Qwen3-32B, düşünme açık (`sade_ornekler.CERCEVE_HAKEM_ISTEMI`); liste hakemi = Gemma 4 yoğun model (`HAKEM_ISTEMI`). Her üretici en az bir başka aileden hakemle denetlenir. Hakemler aynı çalıştırmada geliştirme bölümünde ölçülür (tek tek, iki hakem birlikte, kurallar + iki hakem); kaçırılan hatalar listelenir.
- **S32 – Ek kural filtreleri** (`sade_filtreler.py`; ret nedenleri `terim`, `kip`, `kapsam`):
  - Terim listesi: + sağlararası (karşılık: "sağlığında"), itibarî (karşılık: "nominal"), aynî, alacaklının temerrüdü (borçlu temerrüdü → "gecikme" izinli kalır).
  - `kip_kaybi`: (1) Kaynakta yüklem olarak "-ebilir(ler)/-ebilirse" varsa hedefte izin ya da karşılığı (hakkı, yetkili, mümkün, serbest) olmalı. Sıfat/isim biçimleri ("görülebilir bir yer", "yapılabilmesi") sayılmaz. (2) Zorunluluğun olumsuzu ("zorunda/yükümlü değil", "gerekmez") sayısı aynı kalmalı.
  - `kapsam_kaybi`: lehine, aleyhine (karşılık: "karşı", "zararına"), yalnız/sadece, en az/asgari, en çok/azami, hariç/dışında, dahil, kısmen, tamamen. Kaynakta varsa hedefte kendisi ya da karşılığı olmalı.
  - Ölçüm (400 etiketli çift):

    | Set | Yakalanan hata | Boşa reddedilen doğru çift |
    |---|---|---|
    | v2 kalibrasyon (37 hata / 163 doğru) | 4 | 2 |
    | v3 denetimi (17 hata / 183 doğru) | 7 | 3 |

    v3 sonucu örneklem içidir (kurallar bu hatalardan türetildi), iyimserdir. Kurallar sonrası v3: 10/190 hata (%5,3). Kalan hatalar rol/yön ve sözdizimi: hakem işi (S31).
  - Hacim: 1.806 kabul çiftinin 36'sı reddedilir; en az bir adayı geçen kaynak 1.808 → 1.780 (%1,5 kayıp).
- **S33 – Doğrulama ve kabul ölçütleri:**
  - Etiketli set (v2 200 + v3 200; 54 hata) geliştirme/ayrılmış olarak bölünür. Hakem ayarı geliştirme setinde yapılır, ayrılmış set yalnız bir kez ölçülür.
  - Son kalite denetimi: 400 rastgele kabul çifti. Geçme ölçütü: en çok 9 hata (nokta %2,25; Wilson üst sınırı %4,2). 12/400 (üst %5,2) yetmez.
  - Ölçek: Mevcut 8 kanunda 9.847 kaynak cümle. 5.000+ çift için yeni kanunlar (aşağıda). Ölçek kararı öğrenme eğrisiyle verilir: mT5 1.000 / 2.500 / 5.000 alt kümeyle eğitilip insan test setinde ölçülür.
  - **Etiketli set (uygulandı):** `scripts/etiketli_set.py` → `data/processed/hakem_etiketli.csv` (400 çift, 55 hatalı; 9a2ad89740b9). Aynı (kanun, madde) tek bölümde; katman = (maddede hata var mı, v2/v3), hatalı katmanlarda hatalı çift sayısı yarıya bölünür. Geliştirme: 201 çift, 28 hatalı (v2 19, v3 9). Ayrılmış: 199 çift, 27 hatalı (v2 19, v3 8). Ayrılmış bölüm hiçbir defterde ayar için kullanılmaz.
  - Yeni kanun adayları (külliyatta var, `law_number` + URL ile doğrulandı; uygun cümle sayısı kaba, madde dışlaması öncesi): İİK 2004 ≈1.561, VUK 213 ≈1.430, SGK 5510 ≈1.139, Avukatlık 1136 ≈750, Devlet Memurları 657 ≈700, Anayasa 2709 ≈689, Karayolları Trafik 2918 ≈656, İnfaz 5275 ≈487, Sendikalar 6356 ≈398, İmar 3194 ≈376, İYUK 2577 ≈283, Kat Mülkiyeti 634 ≈269, Kabahatler 5326 ≈180, Arabuluculuk 6325 ≈164, İSG 6331 ≈152, 5651 ≈151, Tebligat 7201 ≈142, KVKK 6698 ≈112. Toplam ≈9.600. Kamu İhale 4734 külliyatta yok. 657 numarasında 1925 tarihli ikinci bir kanun var: URL tertip no ile seçilmeli. Bu kanunların hiçbiri eski→yeni paralel çiftlerde yok (sızıntı yok); insan test seti yalnız ilk 8 kanunu kapsar.
- **S34 – Aşama 1 sonucu ve Aşama 2 (hakem ayarı), 2026-11-26:**
  - Aşama 1 (297 kaynak × 3 üretici × 4 aday; Gemma = `google/gemma-4-31B-it`). Geliştirme setinde: çerçeve v1 yakalama 23/28 (%82), haksız ret 69/173 (%40); liste (Gemma 31B) 18/28 (%64), 14/173 (%8); zincir (kural + iki hakem) 26/28 (%93), 76/173 (%44). Kaynak kabul oranı üretici başına %32–38. Üretici kararı kör işaretlemeden (`kalite_denetimi_uretici.csv`, 295 satır) sonra verilir.
  - Çerçeve v1'in haksız retlerinin çoğu sade eşanlamlıyı terim farkı saymak (tescil → kayıt, hükümsüz → geçersiz, rıza → onay). 44 HAYIR kararının gerekçesi düşünce bölümüyle birlikte atılmıştı: `vllm_uret.py --dusunce-sakla` eklendi.
  - Bazı "doğru" etiketlerin hatalı olduğu görüldü (fesih → iptal, müteselsil → ortaklaşa, fiil → işlem, irat → maaş ...). Etiket hakemliği: `data/processed/asama1/etiket_itiraz.csv` (76 anlaşmazlık; yalnız geliştirme). `etiketli_set.py` düzeltmeleri bölmeden SONRA uygular (bölme ilk etiketlerle yapılır, değişmez; ilk etiket `ilk_hata` sütununda). Ayrılmış sete düzeltme reddedilir. Not: düzeltme yalnız hakemin itiraz ettiği çiftlere bakar, geliştirme ölçümleri hakem lehine kayabilir; tarafsız ölçü ayrılmış settir.
  - Kural değişiklikleri (Aşama 1 adaylarında ölçüldü; geliştirme setinde yakalama aynı: 13/28 hatalı, 3/173 doğru):
    - Sayı: bitişik/ayrık yazım ve rakam eşdeğer ("onbeş" = "on beş" = 15, "ikibinbeşyüz" = 2500, "yüzde ikisi" = %2), tekrarlanan sayı fark sayılmaz (küme karşılaştırması). 37 aday haksız sayı retinden kurtuldu.
    - Kip, ters yön (`izin_eklenmesi`): kaynakta -ebil biçimi ve izin karşılığı yokken hedefte çekimli izin kipi ("davet eder" → "davet edebilir"). 11 aday reddedildi, neredeyse hepsi gerçek hata.
  - Çerçeve v2 (`CERCEVE_HAKEM_ISTEMI_V2`): hata türleri ve hata sayılmayan sade karşılıklar açıkça listelenir; her fark için somut bir "SONUÇ:" satırı istenir, gösterilemeyen fark sayılmaz. Qwen3 düşünme modunda açgözlü çözümleme önerilmediğinden sıcaklık 0,6 ve 3 örneklem; oy eşiği (en az 1/2/3 HAYIR) geliştirme setinde seçilir. Defter: `notebooks/colab_hakem_ayar.ipynb` (v1 örneklemeli ve v2 yan yana; Aşama 1 adaylarında verim).
  - Seçim ölçütü: tahmini kabul hatası = (1 − yakalama)·p / [(1 − yakalama)·p + (1 − haksız ret)·(1 − p)], p = geliştirmedeki hata oranı. Hedef: Aşama 1 zinciri kadar düşük kabul hatası (≈%2) ve belirgin daha az haksız ret (≤%25).
- **S35 – Üretici kararı (Aşama 1 kör denetimi), 2026-11-26:**
  - 295 kabul çifti kör işaretlendi: 31 hata (%10,5). Üreticiye göre: **Gemma 4 31B 3/95 (%3,2; GA %1,1–8,9)**, Qwen2.5-72B 14/100, Qwen3-32B 14/100 (Fisher, Gemma - Qwen'ler: p = 0,004). **Karar: üretici `google/gemma-4-31B-it`.** Çerçeve hakemi (Qwen3) farklı aileden; liste hakemi (Gemma) aynı aileden.
  - Gemma hataları: rol tersine dönmesi (5237 md.250; üç üretici de yanıldı), "ancak" kısıtının cümlenin ikinci yarısına uzanmaması (6102 md.1105), niteleme sözcüğünün ispat unsuruna dönmesi (6502 md.14). Hiçbiri kuralla yakalanmıyor; hakem işi.
  - Dev setteki v1 zinciri tahmini %2 kabul hatası verirken Qwen çıktılarında %14 gözlendi: geliştirme seti eski Gemma 26B çıktılarından oluşuyor, başka üreticinin hata türlerini temsil etmiyor. Gemma 31B gözlemi (%3,2) tahminle uyumlu.
  - Yeni kurallar (işaretli 295'te örneklem içi: 9 hata yakalanır, 1 doğru çift reddedilir; geliştirme v2+v3'te değişiklik yok):
    - Terimler (kaynak deseni, hedef karşılığı): haksız fiil ("haksız bir fiil"), zımni (örtülü, üstü kapalı; "gizli" hata), resen (kendiliğinden; "hemen" ve "doğrudan" kabul edilmez), terkin (silme). `HUKUK_TERIMLERI` değerleri artık tek desen ya da (kaynak, hedef) ikilisi olabilir.
    - Kapsam: kısıtlayıcı "ancak". Cümle başı ya da "ancak," bağlaçtır, sayılmaz. Hedefte ancak / yalnız / sadece / ama / fakat / gerekir / şarttır / koşuluyla olmalı. Sıfat olan "gerekli" karşılık sayılmaz.
    - Havuz: `modern_cumle_havuzu.kesik_kaynak` bent ve sayım parçalarını atar ("..., 3." ile biten, "IV- " ile başlayan). Mevcut havuzda 79 / 7.001. Aşama 3'te havuz yeniden üretilirken uygulanır.
  - Gemma'nın Aşama 1 verimi: kurallardan geçen aday %24 (kopya retleri %41), kaynak kabul %32 (4 aday). Aşama 3'te kaynak başına aday sayısı artırılacak (8).
  - Etiket hakemliği: `etiket_itiraz.csv` içinde 9 etiket "hata" yapıldı (fesih → iptal, sıfat → taraf olma yetkisi, fiil → işlem, tahkikat → soruşturma, müteselsil → ortaklaşa, irat → maaş, objektif → tarafsızlık, resim → harç, ortadan kaldırma → iptal). Geliştirme v2+v3: 37 hatalı / 164 doğru.
  - Aşama 1 işaretlemesi `hakem_etiketli.csv` dosyasına kaynak_set "a1" olarak yalnız geliştirmeye eklendi (295 çift, 31 hata; `uretici` sütunuyla). Ayrılmış setle madde çakışması yok (kaynak seçimi etiketli maddeleri dışlamıştı; `asama1_ekle` denetler). Hepsi v1 zincirinden geçtiği için a1, yeni hakemin v1'in kaçırdıklarını ne kadar yakaladığını ölçer. Ayar defteri iki alt kümeyi ayrı raporlar.

- **S36 – Aşama 2 hakem ayarı, ilk çalıştırma ve v3, 2026-12-02:**
  - Qwen3-32B, 3 örneklem, sıcaklık 0,6. Zincir = kurallar + çerçeve + liste (Gemma).
  - v2+v3 alt kümesi (37 hata / 164 doğru):
    - A1 zinciri: 35/37 yakalama, 67/164 haksız ret, tahmini kabul hatası %2,0.
    - v2, hayir>=1: 36/37 yakalama, 42/164 haksız ret, %0,8.
    - v2, hayir>=2: 34/37 yakalama, 21/164 haksız ret, %2,1.
    - Bu alt küme v2 için iyimser: v2 istemindeki kurum terimi örnekleri (fesih, müteselsil, irat) bu kümenin etiket hakemliğinden geldi.
  - a1 alt kümesi (31 hata / 264 doğru; tamamı v1 zincirinden geçmiş) asıl ölçü:
    - Kurallar 7/31 hatayı yakalar.
    - v2, hayir>=1 zinciri 18/31 hatayı yakalar ve 47/264 doğru çifti reddeder. Kalan: 13 hata / 217 kabul.
    - v2, hayir>=2 zinciri 10/31 hatayı yakalar ve 17/264 doğru çifti reddeder.
    - v1_ornek, hayir>=1 zinciri 21/31 yakalar ama 123/264 doğru çifti reddeder; elendi.
  - Gemma (a1, 95 çift):
    - Kurallardan sonra 3 hata kalır.
    - v2, hayir>=1 bunlardan yalnız 45'i (rol tersine) yakalar; kalan 2/86 kabul.
    - 121 ("ancak" kapsamı) ve 287 (niteleme → ispat unsuru) için v1 ve v2'nin hiçbir örneklemi HAYIR demedi.
  - Gemma kaynak kabul oranı (4 aday): A1 %32,0; v2, hayir>=1 %34,0; v2, hayir>=2 %37,7.
  - Kurallardan sonra kalan 24 a1 hatasının 13'ünde v2'nin üç örnekleminin hiçbiri HAYIR demedi. Düşünce metinlerine göre hakem öğe düşmesini görse de "üslup" sayıyor (86: kapsam genişlemesini yazıp EVET demiş). İki ana tür:
    - Sınırlayıcı öğe düşmesi (9 hata): neden bağı, "kapsamında", sıfat-fiil niteleme, "da".
    - Rol tersine dönmesi (3 hata, 5237 md.250).
  - Çerçeve v3 (`CERCEVE_HAKEM_ISTEMI_V3`), v2'ye üç adım ekler:
    - ROLLER: her eylem için "yapan | kime | kimin yararına".
    - ÖĞELER: A'daki her sınırlayıcı öğe, bağlı olduğu eylemle birlikte B'de tırnakla aranır ve AYNI / DEĞİŞTİ / YOK diye işaretlenir.
    - EKLER: B'de A'da olmayan öğe.
    - Her DEĞİŞTİ / YOK öğesi karşı-örnek testiyle sınanır.
  - v3 için 5 örneklem; max_token 9000. Örnekler bilerek geliştirme setinden alınmadı; bir test, a1 ifadelerinin istemde geçmediğini denetler. Hata türleri a1 kaçaklarından çıkarıldığı için a1 sonucu v3 için yine biraz iyimser. Tarafsız ölçü ayrılmış set (bir kez) ve Aşama 3 kalite denetimidir.
  - Defter: v1_ornek ve v2 önbellekten okunur. Birleşik zincirler eklendi: v2, hayir>=1 ve v3, hayir>=2 ya da >=3. Hücre 7'ye "a1 gemma4" alt kümesi ve "kalan" sütunu eklendi.
  - İkinci etiket hakemliği: `data/processed/asama2/etiket_itiraz_2.csv` (123 çift; gruplar `etiket_itiraz_2_anahtar.csv` dosyasında gizli):
    - A: doğru etiketli, v2 reddetti (56)
    - B: hatalı etiketli, v2 kabul etti (13)
    - C: hatalı etiketli, v2 reddetti (14)
    - D: doğru etiketli, v2 hiç HAYIR demedi; rastgele 40, kontrol grubu
    - Her satırda bir hakem notu var (HAYIR ya da EVET cevabının FARKLAR bölümü); karar gizli.
    - Kontrol ve B/C grupları, etiket düzeltmesinin yalnız hakem lehine işlemesini önler.
    - Birinci turdaki 76 çift alınmadı.
  - `etiketli_set.py`: düzeltme dosyaları (`DUZELTMELER`) a1 eklendikten sonra sırayla uygulanır; a1 satırları da düzeltilebilir.

- **S37 – v3 sonucu, ikinci etiket hakemliği ve ikinci hakem modeli, 2026-12-08:**
  - İkinci etiket hakemliği (`asama2/etiket_itiraz_2.csv`, 123 çift): 8 etiket değişti.
    - A grubu (hakemin reddettiği doğru çiftler): 5/56 hata çıktı.
    - D kontrol grubu (hakemin itiraz etmediği doğru çiftler): 2/40 hata çıktı (5%).
    - B grubu (hakemin kabul ettiği hatalı çiftler): 1/13 hata değil çıktı.
    - Etiket gürültüsü yaklaşık %5 ve hakem tarafında belirgin bir sapma yok.
    - Geliştirme seti yeni haliyle: v2+v3 39 hata / 162 doğru, a1 35 hata / 260 doğru.
    - `hakem_etiketli.csv` = `4936017f6d1a`.
  - Yeni etiketlerle a1 zincir sonuçları (kurallar + çerçeve + liste):

    | zincir | yakalama | haksız ret | Gemma kalan hata | Gemma kaynak kabul |
    |---|---|---|---|---|
    | v2 hayir>=1, 3 örneklem | 22/35 | 43/260 | 2/86 | %34,0 |
    | v3, ilk 3 örneklem, hayir>=1 | 19/35 | 52/260 | 3/83 | %34,0 |
    | v3 hayir>=1, 5 örneklem | 24/35 | 63/260 | 1/76 | %33,0 |
    | v2+v3 havuzu hayir>=2, 8 örneklem | 22/35 | 41/260 | 2/86 | %34,3 |
    | v1+v2+v3 havuzu hayir>=2, 11 örneklem | 24/35 | 84/260 | 2/72 | %28,6 |

  - Sonuç: eşit örneklemde v3 istemi v2'den iyi değil. v3'ün önceki üstünlüğü örneklem sayısından geliyordu. Örneklem artırmak ya da istemleri birleştirmek aynı yakalama / haksız ret eğrisinde ilerliyor. Qwen3-32B istemle aşılamayan bir tavanda.
  - Hiçbir ayarın yakalamadığı hatalar: 5237 md.250'deki rol tersine dönmeleri (114, 273), 121 ("ancak" kapsamı), 123, 157, 171, 240, 250, 253, 98.
  - Karar: ikinci çerçeve hakemi olarak `openai/gpt-oss-120b`.
    - Farklı aile (Gemma ve Qwen'den bağımsız), akıl yürütme düzeyi "high".
    - MXFP4 ağırlıklar yaklaşık 63 GB; A100 80GB'ye sığıyor.
    - v2 ve v3 istemleriyle (`g2`, `g3`), 5 örneklem, sıcaklık 1,0.
    - Tek başına ve Qwen3 ile birlikte ölçülecek (iki hakemden biri reddederse ret).
  - `vllm_uret.py`:
    - `--harmony`: özel tokenler korunur, cevap "final" kanalından, düşünce "analysis" kanalından alınır. Final kanalı yoksa cevap boş kalır, yani HAYIR sayılır.
    - `--akil-duzeyi`: sohbet şablonuna `reasoning_effort` olarak geçer.
  - Defter:
    - Qwen3 önbellek özetleri değişmedi.
    - Tam çalıştırmadan önce 4 çiftlik bir gpt-oss denemesi yapılıyor; KARAR okunamıyorsa durur.
    - Hücre 7 yalnızca zincir satırlarını gösteriyor.
  - Bilinmeyen: gpt-oss-120b'nin A100'de (yerel MXFP4 desteği yok) vLLM ile çalışıp çalışmadığı ve Türkçe hukuk metnindeki başarısı.

- **S38 – Dış ajanla sentetik üretim ve hakemi, 2026-12-09:**
  - Üretim `scripts/harici_uretim.py` ile yapıldı. Dış bir sohbet ajanı havuzdan (`modern_cumle_havuzu*.csv`, kesik bentler hariç) 30'ar cümle alıyor ve sadeleştiriyor. Betik:
    - üretilen metni `kontrol()` kurallarından ve "bolme" kuralından geçiriyor;
    - reddedileni ipucuyla en fazla 3 kez yeniden deniyor.
  - "bolme" kuralı: 25 sözcükten kısa, ';' içermeyen kaynağı daha çok cümleye bölen sade reddedilir. İlk 138 çiftte bu bölmeler çoğunlukla kaynakta olmayan bir sonuç ekliyordu ya da koşulu iddiaya çeviriyordu. Kurala aykırı 61 kabul `geri_al` ile yeniden denendi.
  - İstem iki kez düzeltildi:
    - Cümle bölme zorunlu değil; koşul ile sonucu ayrılmaz.
    - Hiçbir sonuç, hak ya da özet cümlesi eklenmez.
    - Sonuç: bölünen çift oranı %83'ten %6–%15'e indi; Ateşman artışı +30'dan yaklaşık +17'ye düştü; kopya oranı ortalaması 0,58'den 0,63'e çıktı.
  - Dondurulan küme: `data/processed/harici/harici_v2.csv`, 3.450 çift, hash `82be20397b52`.
    - Kanun başına: 6102, 6098, 5237, 4721, 6100, 5271 için 495–522; 4857 için 226; 6502 için 170.
    - Test seti (`test_modern_insan`) ile madde ya da cümle çakışması yok.
    - 434 kaynak cümle, hakem etiketli setteki cümlelerle aynı. Eğitim için sorun değil.
  - Kurallardan geçme oranı: sonuçlanan kaynakların %95,9'u kabul edildi.
  - Anlam hatası tahmini: son 770 kabulden rastgele 10'unda 2 açık hata (5271 md.43'te rol, 4857 md.94'te muafiyetin tanıma dönmesi) ve 2 sınırda durum. Bu düzey Qwen üreticilerine (%10–14) yakın, Gemma 31B'nin (%3) belirgin biçimde üstünde.
  - Bu yüzden çiftler hakem zincirinden geçecek. `colab_hakem_ayar` defterine Hücre 10 eklendi:
    - Qwen3 v2 (3 örneklem), gpt-oss g2 ve g3 (5'er örneklem) ve Gemma liste hakemi oy veriyor.
    - Oylar 1000'lik parçalar hâlinde önbelleğe yazılıyor.
    - Çıktı `asama2/harici_hakem.csv`.
    - Zincir seçimi geliştirme sonuçlarına göre yerelde yapılacak.

  - Gemini 2.5 Pro hakemi (`notebooks/colab_gemini_hakem.ipynb`), 2026-12-09:
    - Colab Pro+ `google.colab.ai` ile API anahtarı olmadan çalışıyor; GPU gerekmiyor.
    - v2 ve v3 istemleriyle önce geliştirme setinde ölçülecek: kurallardan geçen 472 çift (v2+v3 26 hata, a1 28 hata).
    - Her cevap Drive önbelleğine anında yazılıyor; kopan oturum kaldığı yerden sürer.
    - Sonuç iyiyse `HARICI_DE` ile dış üretim çiftleri de oylanacak.
    - Not: Gemini, Gemma ile aynı firmadan. Gemma'nın ürettiği çiftlerde hatalar ilişkili olabilir; çapraz aile için Qwen3 ve gpt-oss zincirde kalıyor.

  - Gemini sonucu, 2026-12-09:
    - Model: `google/gemini-3.1-pro-preview` (2.5-pro listede yok), v2 istemi, tek örneklem.
    - Kota: `google.colab.ai` istemcisi `max_tokens` geçirmiyor; vekil sunucu her çağrıya en kötü durum için ~0,79 $ ayırıyor ve kota ~545 çağrıda bitti. Defter artık aynı vekil sunucuyu OpenAI istemcisiyle `max_tokens=8192` vererek çağırıyor (ayırma ~0,10 $). Kota ~250 çağrı sonra yine bitti. Gemini kotası Colab işlem biriminden ayrı; yenilenme süresi bilinmiyor.
    - Ölçülen: geliştirmede 472 çiftin 428'i; 44 eksik (41 kota, 2 kesildi, 1 kota).
    - Liste hakemiyle birlikte zincir, kurallardan geçen çiftlerde:

      | küme | hakem | yakalama | haksız ret | kalan hata (kabul içinde) |
      |---|---|---|---|---|
      | a1 | Gemini v2 | 22/23 | 46/220 | 1/175 |
      | a1 | Qwen v2 hayir>=1 | 14/23 | 32/220 | 9/197 |
      | a1 | Qwen v3 hayir>=1 | 15/23 | 51/220 | 8/177 |
      | v2+v3 | Gemini v2 | 26/26 | 42/159 | 0/114 |
      | v2+v3 | Qwen v2 hayir>=1 | 22/26 | 34/159 | 2/123 |

    - Gemini, Qwen tavanını aşıyor: a1'de kaçırılan tek hata 98 (5271 md.5, "adli yargı içindeki mahkemeler bakımından"). Qwen ile VEYA birleşimi yakalamayı artırmıyor, yalnız haksız reddi büyütüyor.
    - gpt-oss ölçümü henüz bitmedi.
    - Karar adayı: çerçeve hakemi Gemini v2 olsun (Gemma üreticili çiftlerde aynı firma notu geçerli). Ayrılmış set ölçümü zincir kesinleşince bir kez yapılacak.
    - Engel: dış üretimin 3.450 çifti için kota yetmiyor; kota yenilenince parça parça sürecek (önbellek kaldığı yerden devam ediyor).
  - **gpt-oss-120b sonucu (2026-12-10):** g2 (v2 istemi) ve g3 (v3 istemi), 5 örneklem, sıcaklık 1,0. A100'de g2 4 sa 46 dk, g3 7 sa 49 dk (640 çift). Gemini'nin ölçtüğü satırlarda yan yana (zincir = kural + çerçeve + liste):

    | Alt küme | Çerçeve | Yakalama | Haksız ret | Kabulde kalan hata |
    |---|---|---|---|---|
    | a1 (248) | Gemini v2 | 22/23 | 46/225 | 1/180 |
    | a1 | Qwen v3 hayir>=1 | 15/23 | 53/225 | 8/180 |
    | a1 | g2 hayir>=1 | 16/23 | 129/225 | 7/103 |
    | a1 | g3 hayir>=1 | 19/23 | 115/225 | 4/114 |
    | a1 | Gemini ve g3 hayir>=2 | 23/23 | 98/225 | 0/127 |
    | v2+v3 (185) | Gemini v2 | 26/26 | 45/159 | 0/114 |
    | v2+v3 | g3 hayir>=1 | 24/26 | 89/159 | 2/72 |

    - gpt-oss hem daha az yakalıyor hem iki kat haksız ret veriyor. Gemini'ye eklemek tek bir hata için 52 doğru çifti daha eliyor ve dış üretimde ~40 A100 saati ister. Karar: çerçeve hakemi Gemini v2 tek başına; gpt-oss dış üretimde çalışmaz.
    - `colab_hakem_ayar` Hücre 10: `HARICI_VARYANTLAR = []`, yalnız Gemma liste hakemi.
    - Gemini kotası: colab.ai kotası ~560 çağrıdan sonra bitti; 11 saatte yalnız 2 çağrılık yenilendi. 3.450 çift için yetmez. `colab_gemini_hakem` artık Colab sırlarında `GEMINI_API_KEY` varsa doğrudan Gemini API'yi (ücretli) kullanır; önbellek anahtarı aynı kalır.
    - Kullanıcı ücretli anahtar almadı. Çerçeve hakemliği yerelde Antigravity (Gemini, kullanıcının kotası) ile yapılacak: `scripts/dis_hakem_kaydet.py`.
      - 30'luk partiler, v2 istemi birebir; kayıt `data/processed/harici/harici_gemini_v2.csv`, kaldığı yerden sürer.
      - Önce kalibrasyon: a1'in 287 çifti (API'de eksik 39 çift önce, sonra API'nin oyladığı 248 çift körleme; kimlikler nötr `k0000`). Bitince betik durur; `rapor` etiketle ve API Gemini ile karşılaştırır, kullanıcı `onayla` deyince 3.450 dış çift açılır.
      - Doğrulama: ÇERÇEVE A/B/FARKLAR bölümleri, son satır KARAR, A/B sözcüklerinin anılması, KARAR-SONUÇ tutarlılığı, birebir aynı cevap yasağı, parti kodu, en az 60 sn. API Gemini'nin gerçek 433 cevabının hepsi bu doğrulamadan geçiyor.
      - Risk: tek çağrı yerine 30 çiftlik bağlam ve ajan modu kalibrasyonu değiştirebilir; bu yüzden kalibrasyon şartı var. Ajan etiketli dosyaları (hakem_etiketli.csv, gemini_gelistirme.csv, spec) okuyabilir; istem yasaklıyor ama betik engelleyemez.
      - Geçiş 1 kalibrasyonu (30'luk parti, çift başına ~3 sn): yakalama 22/28, haksız ret 24/259, kalan 6/241 (%2,5). API Gemini aynı satırlarda kalan 1/180; Antigravity aynı satırlarda 5/212, API ile uyum 206/248. Ajan daha yumuşak. Kaçanlar: 4721 md.197, 635; 5271 md.5; 6102 md.1105; 4857 md.53; 6502 md.14.
      - Onay verilmedi. Geçiş 2 eklendi (`--gecis 2`): 10'luk parti, karışık sıra, yeni kimlikler, ayrı dosyalar. Amaç: küçük parti tek başına daha iyi mi, iki geçişin birleşimi (ikisi de EVET) API düzeyine iner mi.
      - Geçiş 2 bağımsız değil: aynı Antigravity sohbetinde yapıldı, cevapların 217/287'si geçiş 1 ile %95+ aynı metin (benzerlik medyanı 1,0). Uyum 279/287; geçiş 2 yalnız 8 çifte ek HAYIR verdi. Sonuç: yakalama 24/28, haksız ret 30/259, kalan 4/233 (%1,7). API ölçülen satırlarda 3/204; API 1/180. İki geçişin de kaçırdığı: 4721 md.197, 635; 5271 md.5; 6502 md.14. Qwen birleşimleri kalanı yalnız g3 hayir>=3 ile 2/184'e indiriyor (haksız ret 77/259).
      - Çare: `kaydet` artık başka geçişteki cevaba %85+ benzeyen cevabı reddediyor (`KOPYA_ESIGI`). Yeni geçiş yeni sohbette başlamalı.
      - Geçiş 3 (yeni sohbet, bağımsız: geçiş 1/2 ile metin benzerliği medyanı 0,44): yakalama 25/28, haksız ret 36/259, kalan 3/226.
      - **G2 ve G3 ikisi de EVET:** yakalama 26/28, haksız ret 44/259, kalan 2/217 (%0,9). API'nin satırlarında 22/23, 38/225, kalan 1/188; API 22/23, 46/225, 1/180. Yani API düzeyi, daha az haksız ret. Kaçanlar: 4721 md.635, 6502 md.14. Çoğunluk oyu (2/3) daha kötü (kalan 5/236).
      - **Karar:** dış üretim zinciri = kurallar + Gemma liste + Antigravity geçiş 2 EVET + geçiş 3 EVET. İki geçiş ayrı sohbetlerde; `onayla --gecis 2` ve `--gecis 3` kullanıcı tarafından çalıştırılır.
      - **2026-12-12 Gemini kotası bitti** (harici: geçiş 2 320/3450, geçiş 3 940/3450). GPT'ye geçiş = **geçiş 4**: Gemini kalibrasyonu GPT'ye aktarılamaz, önce kendi 287 a1 kalibrasyonu (karışık sıra, random_state=4), sonra harici. Geçiş ≥4'te harici sırası: önceki geçişlerde hiç oylanmamış çiftler önce (h00940–h03449), sonra 1 oylu, sonra 2 oylu. Zincirin GPT'li hali kalibrasyon raporundan sonra kararlaştırılır.
      - **G4 (GPT) a1 kalibrasyonu** (zincir = kural + çerçeve + liste): G4 27/28, haksız ret 79/259, kalan 1/181 (%0,55); API satırlarında 23/23, 70/225, 0/155. GPT daha sıkı: kalan hata en düşük, haksız ret Gemini'nin ~2 katı. Bileşimler: G2&G3 26/28, 44, 2/217; çoğunluk(G2,G3,G4) 26/28, 40, 2/221; G4|(G2&G3) 26/28, 38, 2/223; G4&G3 27/28, 82, 1/178; G4|G3 25/28, 33, 3/229. Tek kaçan (G4): 6502 md.14 (gemma4).
      - **Karar (harici):** h00940–h03449 (yalnız G4) = G4 EVET; h00320–h00939 (G3+G4) = G4 EVET (G3 ile VE ölçülebilir kazanç vermiyor); h00000–h00319 (G2+G3+G4) = çoğunluk. GPT kotası 0–939'a yetmezse oralarda Gemini kararı (G2&G3 / G3) kalır.
      - **GPT kotası da bitti** (G4 harici 680: h00940–h01619; 1.830 çift oysuz). Kullanıcı kararı: hangi kota önce yenilenirse o çalışır. Geçiş 3 (Gemini) yalnız başka geçişte oylanmamış çiftleri **sondan başa** (h03449→) alır, oysuz çift kalmayınca "BİTTİ" der; geçiş 4 (GPT) h01620'den ileri. Diğer geçişin açık partisi oy sayılır (çakışma yok); geçiş 3'ün açık partisi bu arada başkasınca oylanmışsa bırakılır. Yalnız G3 oylu çiftlerde kalan hata %1,3 (a1), kullanıcı kabul etti. mT5 verisi hepsi bitince tek seferde birleştirilir.
      - **Geçiş 5 (Claude) kalibrasyonu** (a1, 287): yakalama 23/28, haksız ret 8/259, kalan 5/256 (%2,0); G1&G5 25/28, 26/259, 3/236. G4 (1/181) ve G3 (3/226) gerisinde: fazla hoşgörülü. Kullanıcı kararı (2026-12-12): G5 **yalnız yedek oy**. `YEDEK_GECISLER = {5}`: G5'in oyları ve açık partisi G3/G4 sırasında oy sayılmaz; G3/G4 aynı çiftleri yine oylar ve G5'in önüne geçer. G5 asıl geçişlerin oylamadığı çiftleri ileri sırayla alır. Sonda yalnız G5 oylu çiftler için al/at kararı, kalan çift sayısı görülünce verilir.
      - **2026-12-13 G5 durdu, GPT devam** (kullanıcı kararı): G5 harici 1.040 çift (h01630–h02669, parti 30–132), 34 HAYIR; parti 133 (h02660–h02669) açık kaldı, cevaplanmadı. G4 artık **kayıtlı** G5 oylarını sırada sayar (açık partisini saymaz): önce kendi açık partisi h01620–h01629, sonra G5'in kaldığı yerden oysuz çiftler, G5'li çiftlere en sonda döner. G3 sırası değişmedi (G5 oylarını saymaz). Testler 187 geçti.
      - **2026-12-13 G4 G5'li çiftleri oylamaz** (kullanıcı kararı): G4 oysuz çift kalmayınca `BİTTİ` der (`OYSUZDA_DURAN_GECISLER = {3, 4}`); G5'li (1.030) ve G2/G3'lü çiftleri yeniden oylamaz. Karar anında G4 için oysuz kalan 310 çift (+ açık partisi). G5-tek çiftlerin tut/at kararı sonda. Testler 188 geçti.
      - **2026-12-13 hakemlik bitti, zincir uygulandı.** G4 son parti 177 (harici 1.480: 980 EVET, 500 HAYIR); oysuz çift 0. Oy dağılımı (çakışma yok): h00000–h00319 G2+G3 (320), h00320–h00939 yalnız G3 (620), G4 1.480, yalnız G5 1.030. Kullanıcı kararı: **G5-tek çiftler tutulur** (G5 kararı geçerli). `scripts/harici_zincir.py` → `data/processed/harici/harici_zincir.csv` (`kabul` = Gemma liste EVET ve çerçeve EVET; çerçeve: G4 varsa G4, G2+G3+G4 varsa çoğunluk; G4 yoksa oylayan Gemini geçişlerinin hepsi EVET; yalnız G5 ise G5). Sonuç: liste reddi 224; kabul G2&G3 270/320, G3 545/620, G4 943/1.480, G5 938/1.030; **toplam 2.696/3.450**. Testler: `tests/test_harici_zincir.py` 11 geçti.
      - **2026-12-13 mT5 birleştirmesi** (kullanıcı kararları; düzeltmeyle): `scripts/sentetik_birlestir.py` → `data/processed/sentetik_modern_sade.csv` = **yalnız dış üretim, 2.695 çift** (eğitim 2.425, doğrulama 270; madde düzeyinde %10, madde 1.556/150, sızıntı yok). Eski 1.258 satırlık dosya `sentetik_modern_sade_yedek_1258.csv` olarak yedeklendi. Kullanıcı `sentetik_modern_sade_v3_ek.csv` (1.806) tabanını istedi; **eklenmedi**, çünkü kalite denetiminden kaldı (%8,5 hata, S19 eşiği %5): ~150 hatalı çift toplam hatayı ~%1,5'ten ~%4,5'e çıkarırdı. İstenirse `--taban sentetik_modern_sade_v3_ek.csv` (taban kümesi korunur, yinelenen cümlede dış üretim tutulur, ortak maddeler tabanın kümesini alır). 1 çift (h00497, 5271 md.44) `test_gercek` ile aynı cümle: atıldı. `colab_egitim_sade_v2` (.py/.ipynb): `SENTETIK_ORAN = None` = sınırsız (önceki 1,0 sentetiği gerçek eğitim satırı sayısına, 758, kırpıyordu). Testler 201 geçti. Sonra S8 gereği `val_modern` en az 300: `--en-az-dogrulama 300` → eğitim 2.395, doğrulama 300 (madde 1.534/172).
      - **2026-12-13 Uygulama 7. adım: `colab_egitim_sade_v2` yeniden yazıldı** (3. tur defteri `notebooks/colab_egitim_sade_v2_3tur_yedek.py`). `DENEY = "E1"|"E2"` → `hukuki_model_e1/e2` (klasör varsa durur, üzerine yazmaz). E1 yalnız sentetik; E2 + eski→yeni `modernleştir: ` (sentetik eğitimin ≤%30'u). Yargıtay yok. S11 ayarları (LR 3e-4, 8 epoch, %5 warmup, wd 0,01, dropout 0,1, yarım epoch'ta değerlendirme). Seçim skoru (S9) = val_modern SARI − 5 (sayı koruma < %98) − (referansın eklediğinden fazla olumsuzluk ekleyen çıktı sayısı); "kopya tabanı" kopyada 0 olduğu için taban referans alındı. Erken durdurma sabır 2, eşik 0,5. Sayı/olumsuzluk `sade_filtreler` (Drive'dan). `URETIM_AYARLARI` = ışın 4, max_length 256, tüm tekrar yasakları kapalı, repetition_penalty 1,0 (alt sözcük düzeyinde yasak hukuk kalıplarını bozar, H3); doğrulama, test ve kaydedilen generation_config aynı. Fallback yok, kısa çıktılar `isaretli` sayılır. Test: insan 128 (SHA-256 doğrulanır), altın 17, eski_yeni tam 213 / temiz 171; E0 (v3), E1, E2 aynı ayarla; ölçüler SARI, Ateşman kazancı, sayı koruma, eklenen olumsuzluk, BERTScore-kaynak, kopyalama, işaretli; S20 kazanan kuralı yazdırılır. Yerel duman testi (küçük rastgele MT5, gerçek veri dosyaları, E1 ve E2): tüm hücreler çalıştı. Not: `app.py` hâlâ `no_repeat_ngram_size=3, repetition_penalty=1.15` sabit kullanıyor; 9. adımda (AKTIF_MODEL) generation_config'e bağlanmalı.
      - **2026-12-13 Colab düzeltmesi ve E1 sonucu.** Colab'da protobuf (6.33.6) transformers'ın sentencepiece dönüştürücüsünden (gencode 7.36.1) eski olduğu için `AutoTokenizer.from_pretrained("google/mt5-base")` TikToken'a düşüp çöktü; tokenizer artık `hukuki_model_v3/tokenizer.json`'dan yükleniyor (aynı mT5 sözlüğü, boyut 250.100, pad 0, eos 1 denetlenir). Veri ve defter Drive'a kopyalandı (eski Drive dosyaları `*_3tur.csv`). **E1** (yalnız sentetik): erken durma 5,5 epoch, en iyi 4,5 epoch (secim_skoru 53,58, val_modern SARI 54,58). Test (E0 → E1): insan SARI 35,24 → 41,62, Ateşman kazancı 1,9 → 11,1, sayı koruma %87,5 → %98,4, eklenen olumsuzluk 1 → 3 (referansın kendisi 3); altın SARI 21,72 → 38,59; eski_yeni temiz SARI 59,81 → 38,58. S20: SARI +5 ve sayı ≥%98 geçti; olumsuzluk ≤ E0 ve eski_yeni temiz ≥50 kaldı → **E1 kazanan değil**, kural sonradan değiştirilmez. E1 eski→yeni çifti görmediği için eski_yeni düşüşü beklenen; E2 bunu ölçecek. Örnek çıktılarda E1 daha sade ama ara sıra dil bilgisi hatası var ("olmadığının anlaşılırsa", "isteğin sağlayıcıya verildikten sonra").
      - **2026-12-13 E2 sonucu ve hata incelemesi.** E2 erken durma ~4. epoch (adım 776/1560); en iyi 3. epoch (secim_skoru 45,37, val_modern SARI 51,37). Son iki değerlendirmede val loss ve val SARI hâlâ iyileşiyordu; düşüşü sayı koruma −5 cezası (%95,0) getirdi, yani E2 erken kesilmiş olabilir. Test (E0 / E1 / E2): insan SARI 35,24 / 41,40 / 42,82; sayı %87,5 / %98,4 / %97,7; eklenen olumsuzluk 1 / 3 / 2; altın SARI 21,72 / 38,59 / 35,06; eski_yeni temiz SARI 59,81 / 38,48 / 43,75. S20: **kazanan yok** (E2 sayı, olumsuzluk ve eski_yeni koşullarında kaldı); AKTIF_MODEL değişmedi. İnsan testi tahminlerinin elle incelemesi (Drive `test_tahminleri_*.csv`): (1) S20 olumsuzluk ölçüsü yalnız *eklenen* olumsuzluğu sayıyor, *silineni* saymıyor, ve yanlış pozitif veriyor ("isteği bulunmasa dahi" → "isteği olmadan" eklenmiş sayılıyor). Silinen olumsuzluk: E0 4 (biri gerçek anlam tersine dönmesi: "anlaşılmıyorsa" → "anlaşılıyorsa"), E1 1 (yanlış pozitif), E2 1 (gerçek: "yükümlü değildir" → "zorundadır"). Eklenenlerden gerçek hata: E0 1 (tekrar), E1 1 ("Yasal bir neden olmadan" uydurma ek), E2 1 ("görüşememe yapılamaz"). (2) Sayı hataları: E0 16 cümle, birçoğu gerçek (2821→2822, 180→120, "onbeş yıldan onbeş yıla", adli para cezası silinmiş, atıf maddeleri silinmiş); E1 2 ("13)" bent numarası düşmüş, 77→78); E2 3 (aynı ikisi + 785 atfı silinmiş). Sonuç: modern metinde sadakat ve sadeleştirmede E1 > E2 > E0; S20'nin olumsuzluk koşulu E0'ın gerçek hatalarını görmüyor. eski_yeni koşulunda E1 hiç eski→yeni çifti görmedi, E2 onları `modernleştir:` önekiyle öğrendi ama testte `sadeleştir:` ile ölçüldü; E0 ise eski→yeniyi doğrudan `sadeleştir:` ile ve daha çok veriyle öğrenmişti.
      - **2026-12-13 E3 ön kaydı (kullanıcı kararı "e3 eğitelim"; E3 eğitilmeden ve ölçülmeden önce yazıldı).** Sapma: S20 test sonuçları görüldükten sonra değiştirildi; gerekçe yukarıdaki hata incelemesi. Değişiklikler E1/E2'nin sonucunu değiştirmiyor (ikisi de eski_yeni koşulunda yine kalıyor). **E3 verisi:** sentetik eğitim 2.395 + `egitim_gercek` eski→yeni çiftleri `sadeleştir: ` önekiyle (E2'deki gibi sentetiğin en fazla %30'u). Sayıları (`sayilar`) ya da olumsuzluk sayısı (`olumsuz`) değişen eski→yeni çiftler atılır: 758 → 611 (147 atıldı), tümü girer. **Seçim:** S9 cezası iki yönlü: olumsuzluk sayısını değiştiren (ekleyen ya da silen) val_modern çıktısı, referansın değiştirdiğinden fazlaysa fazlası kadar −1. Erken durma sabrı 3 (eşik 0,5). Diğer S11 ayarları aynı. **Düzeltilmiş S20 (E0–E3 hepsine uygulanır):** insan SARI ≥ E0 + 5; insan sayı koruma ≥ %98; insan testinde olumsuzluğu değişen çıktı sayısı ≤ E0 (E0 = 5, referans = 4); eski_yeni temiz SARI ≥ 50. Birden çok deney geçerse en yüksek insan SARI'sına 3 puandan yakın olanlar arasından en basit olan (E1 < E2 < E3) seçilir. Defter: `DENEY = "E3"` → `hukuki_model_e3`. Hücre 9, Drive'da kayıtlı `test_tahminleri_*.csv` dosyaları aynı test satırlarına aitse E0/E1/E2'yi yeniden üretmeden okur (aynı `URETIM_AYARLARI`, üretim belirlenimci). Yerel duman testi (E3, önbellek ve uyumsuz önbellek yolları): tüm hücreler çalıştı. Not: E3 sonrası insan test seti üçüncü kez kullanılmış olacak; yeni bir deney turu için taze insan test seti gerekir.
      - **2026-12-13 E3 sonucu.** Erken durma 6. epoch (adım 1128/1504); en iyi 4,5. epoch (secim_skoru 42,22, val_modern SARI 53,22, val eski_yeni SARI 49,48). Test (E0 / E1 / E2 / E3): insan SARI 35,24 / 41,40 / 42,82 / **42,06**; sayı koruma %87,5 / 98,4 / 97,7 / **99,2**; olumsuzluğu değişen 5 / 4 / 3 / **1** (referans 4); Ateşman kazancı 1,9 / 11,1 / 7,6 / 9,1; altın SARI 21,72 / 38,59 / 35,06 / 36,85; eski_yeni temiz SARI 59,81 / 38,48 / 43,75 / **46,80** (olumsuzluğu değişen 17 / 11 / 11 / 7). Düzeltilmiş S20: E3 ilk üç koşulu geçti, eski_yeni temiz ≥ 50 koşulunda kaldı → **kazanan yok**, AKTIF_MODEL değişmedi. İnsan testinde E3'ün gerçek hataları: 77 → 78 (E1/E2'de de var) ve uzun bir bent listesinde d) bendinin düşmesi. E0'ın eski_yeni üstünlüğü sızıntıdan gelmiyor: E0 eğitimi (`egitim_gercek_3tur.csv`, 1.974 çift) ile test eski_yeni kaynakları arasında Jaccard ≥ 0,8 yakın kopya 0. Fark büyük olasılıkla E0'ın yaklaşık 3 kat fazla eski→yeni çiftiyle eğitilmesinden geliyor.
      - **2026-12-13 Sapma: E3 aktif model (kullanıcı kararı, seçenek 2).** S20 (düzeltilmiş) kazanan vermedi; kullanıcı E3'ü kayıtlı sapma olarak seçti. Gerekçe: E3 insan testinde SARI (+6,8), sayı koruma (%99,2) ve olumsuzluk değişiminde (1) E0'dan iyi; eski_yeni temiz SARI'de eşiğin 3,2 altında, ama eski_yeni'de de E0'dan daha az anlam bozuyor (olumsuzluğu değişen 7'ye 17). Bedel: eski kanun dilindeki girdilerde E0'a göre daha düşük SARI. Uygulama 9. adım: `app.py` `AKTIF_MODEL = "hukuki_model_e3"` (v4→v3→v2 taraması kaldırıldı; klasör yoksa sözlük moduna düşer); `src/model.py` `_generation_kwargs` sabit `no_repeat_ngram_size=3, repetition_penalty=1.15`'i bırakıp modelin `generation_config`'ini kullanıyor (S6). Arayüzde girdi uzunluğuna göre `max_new_tokens` sınırı ve kısa çıktıda kaynağı döndüren koruma duruyor (testte yoktu).
      - **2026-12-14 E4 hazırlığı (kullanıcı kararı: iki yeni test seti, eski veri ayrı yedek, sonra E4).** (1) **Veri sürümü v1 donduruldu:** `data/processed/surumler/v1_e1_e2_e3/` ve Drive `hukuki_sadelestirme/surumler/v1_e1_e2_e3/` (MANIFEST.json, SHA-256 + satır sayısı; yerel ve Drive özetleri aynı). (2) **E4 eski→yeni eğitim verisi** ayrı dosya: `egitim_gercek_v2.csv` = `sade_veri_hazirla.py --max-kopya 1.0 --kanun-ust-siniri 0 --egitim-cikti ...` (yeni `--egitim-cikti` seçeneği diğer dosyalara dokunmaz). 1.466 çift (v1 758): 6762-6102 991 (v1'de 300 sınırı vardı; eski_yeni testinin 142/213'ü bu kanundan), 818-6098 207, 1412-5271 134, 1086-6100 112, 765-5237 22. Neredeyse kopya filtresi kapalı. (3) **İnsan testi v2 kaynakları:** `scripts/insan_test_v2.py` → `test_modern_kaynak_v2.csv` (128 cümle, seed 2026). Ek havuz 6 kanunun maddelerinin çoğunu kapsadığı için dışlama ölçütü "havuzda olmak" değil "herhangi bir modelin eğitimine/doğrulamasına girmiş olmak": tüm sentetik sürümler, v1 test kaynakları, eski→yeni çiftlerinin TÜM yeni kanun maddeleri (v1 yalnız test/doğrulamayı dışlıyordu), few-shot ve altın benzeri maddeler. Kullanılmamış madde azlığı: İş Kanunu 3, Tüketici 5; açık pay diğer 6 kanuna (20'şer). `aday_cumleler` `modern_cumle_havuzu.py`'den fonksiyon olarak çıkarıldı (davranış aynı, testler geçti). Taslaklar (Claude) `test_modern_insan_v2_taslak.csv`; kullanıcı E/D/H kararı verir, `insan_test_v2.py --dondur` en az 100 kabul ister, `test_modern_insan_v2.csv` + `.sha256` yazar. Not: dış üretim üreticisi de bir LLM olduğu için taslak üslubu sentetiğe yakın olabilir; kullanıcı düzeltmesi bunu dengeler. (4) **Eski→yeni testi v2:** mevcut 5 kanun çiftinin bütün hizalanmış maddeleri eğitim/doğrulama/teste dağıtılmış; temiz yeni set için yeni kanun çifti gerekir. 743 (1926) Latin harfli serbest metin yok. Aday: 551/554/556 sayılı KHK'lar (1995) → 6769 SMK (2016); eski metinler WIPO Lex'te, 6769 yerel külliyatta. İndirme kullanıcı onayı bekliyor.
      - **2026-12-14 Eski→yeni testi v2 ve E4 ön kaydı (E4 eğitilmeden ve v2 testleri hiçbir modelde ölçülmeden önce yazıldı).** Kullanıcı onayıyla WIPO Lex'ten 551 (WIPO 10888), 554 (10850), 556 (10814) KHK Türkçe metinleri `data/external/kanunlar/<no>.txt` olarak indirildi (551 için 18456 kaydı başka kanunun PDF'ini veriyordu, atlandı). `scripts/eski_yeni_test_v2.py` → `test_eski_yeni_v2.csv`: 6769'a hizalama (eşik 0,40), `kalite_filtresi`, tekil kaynak, herhangi bir eğitim/test dosyasında geçen cümle atılır. **443 çift (551: 224, 554: 113, 556: 106), temiz 295**, kopya oranı %65,2 (v1 %62,3). SHA-256 `6fc4c077e8d1a35a5bba7cfda9052e1a905848be9c30ddf6ec5b68a15d83cfd6`. 1995 dili 1926 kanunlarından yeni olduğu için v1 sayılarıyla doğrudan kıyaslanmaz. **E4:** E3 ile aynı (sentetik 2.395, `sadeleştir:`, sayı/olumsuzluk süzgeci, sabır 3, aynı doğrulama), tek fark eski→yeni verisi `egitim_gercek_v2.csv` ve %30 sınırı yok: süzgeçten sonra 1.253 çift (E3'te 611). **E4 kuralı (yalnız v2 testleri, AKTIF_MODEL E3'e göre):** eski_yeni_v2 temiz SARI ≥ E3 + 3; insan_v2 SARI ≥ E3 − 2; insan_v2 sayı koruma ≥ %98; insan_v2 olumsuzluğu değişen çıktı ≤ max(E3, referans). Hepsi geçerse E4 aktif olur, yoksa E3 kalır. v1 testleri ve eski S20 yalnız bilgi amaçlı raporlanır. Defter: `DENEY = "E4"`; v2 testleri SHA ile doğrulanır (insan v2 özeti dondurmadan sonra CONFIG'e yazılacak, boşken E4 çalışmaz); kayıtlı tahminler artık cümle düzeyinde okunur (eski modeller yalnız yeni test cümlelerini üretir). Duman testi (E4, yarım önbellek): tüm hücreler çalıştı.
      - **2026-12-14 İnsan testi v2 donduruldu.** Kullanıcı incelemesi: E 99, D 25, H 4 (2, 15, 69, 124: yüklemsiz bent/tanım parçaları). `test_modern_insan_v2.csv` **124 çift** (5271 20, 5237 20, 6102 20, 6100 20, 6098 19, 4721 18, 6502 4, 4857 3), v1 ile ortak kaynak yok. SHA-256 `c5982969e56a5f839f9ceef6d7efc8c0d8b38e625c175bf1eaf8bd16ff01eee2` (defter CONFIG'inde). Not: satır 35'in düzeltmesi "iki durumda" ekliyor; `sayilar` bunu sayı sayar, yalnız referans satırının sayı ölçüsünü etkiler. Defter Drive'da `Colab Notebooks/colab_egitim_sade_v2_e4.ipynb`; v2 testleri ve `egitim_gercek_v2.csv` Drive'da. Duman testi (gerçek dondurulmuş dosyayla): 11 hücre çalıştı.
      - **2026-12-14 E4 sonucu: kural geçmedi, E3 aktif kalır.** Eğitim: en iyi kontrol noktası epoch 3,0 (seçim skoru 44,00; doğrulama SARI modern 50,00, eski_yeni 51,29), sabır 3 ile 4,5'te durdu. v2 testleri (E0/E1/E2/E3/E4): insan_v2 SARI 30,89/46,82/46,70/47,56/46,43, sayı %93,5/100/98,4/99,2/99,2, olumsuz değişen 1/3/1/2/0 (referans 6); eski_yeni_v2 temiz SARI 35,41/34,20/35,08/36,06/35,46 (kopya 17,85, referans 96,75). E4 kuralı: eski_yeni_v2 temiz ≥ E3+3 HAYIR (35,46 < 39,06), diğer üçü EVET. v1 (bilgi): E4 insan 43,38, sayı %96,1, eski_yeni temiz 50,14 (eski S20'de yalnız sayı koşulu HAYIR). **Yorum:** v2'de E0 dahil tüm modeller eski_yeni'de kopyanın ~18 puan üstünde ve birbirine 2 puan içinde; E0'ın v1'deki 59,81'i ve E4'ün v1'de 50'yi geçmesi TTK (6762→6102) ağırlıklı eğitim verisinin v1 testindeki TTK çoğunluğuyla örtüşmesinden geliyor, genel eski→yeni becerisi değil. Daha çok eski→yeni verisi alana özgü kazanç veriyor. Modeller v2'de %84-94 kopyalıyor, referans %66: kanun değişikliği metni sadeleştirmeden fazlasını (içerik/terim değişikliği) içeriyor. E4 örneğinde anlam hatası: "İlk itirazların" → "İkinci itirazların" (insan v1).
      - **2026-12-14 Karar (kullanıcı seçimi bana bıraktı): eski→yeni SARI kazanan koşulu değil, bilgi ölçüsü.** S20'deki "eski_yeni temiz SARI ≥ 50" kaldırıldı (gerekçe S20 notunda). Sonuç: E3, S20'nin kalan üç koşulunu (insan SARI ≥ E0+5, sayı ≥ %98, olumsuzluğu değişen ≤ E0) geçen modeller E1 ve E3 (v1: insan SARI 41,40 / 42,06). Sadelik kuralı (en iyiye 3 puandan yakın en basit) bu üç koşulla uygulansaydı **E1** seçilirdi. E3'ün aktif kalması kayıtlı sapmadır (kullanıcı kararı, 2026-12-13); bilgi olarak v2'de de E3 E1'den iyi ya da eşit (insan_v2 SARI 47,56 / 46,82, olumsuzluğu değişen 2 / 3, eski_yeni_v2 temiz 36,06 / 34,20), ama v2 sonuçları bu karar için önceden kayıtlı ölçüt değildir. Bu deney turu kapandı: aktif model `hukuki_model_e3`. Sıradaki açık iş: hakem zincirinin ayrılmış setle tek seferlik ölçümü (zincir 2026-12-13'te uygulandı).
      - **2026-12-14 Arayüz düzeltmesi (kullanıcı: "app.py yeterince iyi çalışmıyor").** Hatalar: örnek düğmeleri ve Temizle metin kutusunu güncellemiyordu (anahtarlı `text_area` `value=`'yu yok sayar; artık geri çağrı kutunun anahtarını yazar); yüklenen dosya her yeniden çalıştırmada düzenlemenin üzerine yazılıyordu; eğitilmemiş `google/mt5-small` seçeneği ve etkisiz sıcaklık/uzunluk/ışın kaydırıcıları kaldırıldı (üretim test ayarıyla). Anlam güvenliği (`src/model.py`): cümle çıktısı sayıyı ya da olumsuzluk sayısını değiştirirse kullanılmaz, kaynak cümle kalır (`anlam_denetimi`); art arda ≥3 sözcük karşılıksız silinirse uyarı (`dusen_ifadeler`; insan testinde E3 tahminlerinin %4'ünde tetikleniyor, ör. TCK 25'te "saldırı ile orantılı biçimde" düştü). Arayüz: çıktıda kalan ağır terimler altı çizili + ipucu, cümle cümle karşılaştırma (silinen/eklenen sözcük), örnekler modern kanun maddeleri (eski dil örneği "model burada zayıf" etiketli), giriş metninde modelin sınırı ve "hukuki danışmanlık yerine geçmez" notu. Testler 212 geçti; AppTest ve tarayıcıda denendi.

## 4. Uygulama sırası

Sıra önemli: test seti sentetik üretimden önce ayrılmalı, yoksa test maddeleri eğitime sızar.

1. `scripts/modern_cumle_havuzu.py`: Test maddelerini (~130 cümle) ayır ve havuzdan çıkar. Few-shot maddelerini (6098 md.341, 6502 md.61, 5237 md.206, 5271 md.321) havuzdan çıkar.
2. Qwen3-14B ile test taslağını üret. Kullanıcı düzeltir. `test_modern_insan.csv` dosyasını ve SHA-256 özetini dondur.
3. `colab_sentetik_veri_uret.py` dosyasını güncelle:
   - 8 few-shot örneği
   - yeni eşikler
   - olumsuzluk regex'i
   - atıf hariç kopya oranı
   - madde düzeyinde few-shot hariç tutma
   - 8 örneğin filtreden geçtiğini doğrulayan `assert`
4. Colab A100'de sentetik veriyi üret. Kabul edilen çift sayısı 2.500'ün altındaysa `ADAY_SAYISI=4` ile tekrarla.
5. Kalite denetimi: 150 kabul + 50 ret. Anlam hatası %5'i aşarsa 3. adıma dön.
6. `scripts/sade_veri_hazirla.py` dosyasını güncelle: `--agirlik-tekrar 1`, TTK üst sınırı 300, temiz/tam test bayrağı.
7. `colab_egitim_sade_v2.py` dosyasını güncelle:
   - deney seçimi (E1/E2)
   - `modernleştir:` ön eki ve %30 oran
   - Yargıtay görevi kapalı
   - `val_modern` / `val_eski_yeni` ayrımı
   - bileşik seçim skoru
   - S11 hiperparametreleri
   - ortak `URETIM_AYARLARI`
   - fallback kaldırma
   - SHA-256 doğrulaması
   - E0 dahil rapor
8. E1 ve E2'yi eğit. E0 dahil üç modeli değerlendir ve kazanan kuralını uygula.
9. `app.py`: `AKTIF_MODEL` ayarını ekle ve kazanan modele çevir.

## 5. Kapsam dışı (sonraki tur)
- Yargıtay özet görevi ablation'ı
- mt5-large
- Birden fazla seed
- `encoder_no_repeat_ngram_size`'ın terim listesiyle sınırlı bir versiyonu

## 6. Riskler
- `val_modern`'in referanslarını Gemma üretiyor. Model seçimi Gemma'nın üslubuna kayabilir; final kararın insan test setinde verilmesi bunu dengeler.
- Sıkı filtreler kabul oranını düşürebilir; 2.500 çiftin altında kalınırsa aday sayısı artırılır.
- İnsan test seti n≈100 için CI yaklaşık ±3.4. Kazanan eşiği (+5) bu yüzden seçildi.
- Teşhis feedback loop'u yalnızca kayıtlı tahminleri ölçüyor. H2 ve H5'in nedensel doğrulaması ancak E1/E2 eğitimleriyle yapılabilir.

## S39 – Bağımsız insan değerlendirmesi v3 (2026-12-17, ön kayıt)
- Neden: v2 (124) anlam koruma kuralları geliştirilirken incelendi; bağımsız ölçüm için yeni set gerekir.
- Kaynak: `scripts/insan_degerlendirme_v3.py sec` → `test_modern_kaynak_v3.csv` (100 cümle, 6 kanun; 4857 ve 6502'de kullanılmamış madde kalmadı). v2 kuralı + v2 kaynak maddeleri ve cümleleri dışlandı. Seed 2027.
- Sistemler: E3 ve E1, uygulama akışıyla (HybridSimplifier + anlam koruma), CPU, kayıtlı üretim ayarları.
- Değerlendiriciler (kullanıcı kararı): kullanıcı (form_ben) + bir hukukçu (form_hukukcu).
- Form: kör, karışık sıra; aynı aday bir kez sorulur. Ölçütler: anlam 0–2, sadelik 1–5 (kaynağa göre), dil 1–3. Yönerge: `data/processed/degerlendirme_v3/YONERGE.md`.
- Ön kayıtlı başarı (E3): anlam=0 (herhangi bir değerlendirici) ≤ %10; sadelik ort ≥ 3,0; dil ort ≥ 2,5. Anlam kappa < 0,40 ise sonuç "kesin değil" yazılır. E1–E3 farkı bu setle yalnız bilgi amaçlı raporlanır.
- Kurallar: set ve form bir kez üretilir; puanlamadan önce kural/model değişmez; değerlendirici çıktıları ve anahtarı görmez.
