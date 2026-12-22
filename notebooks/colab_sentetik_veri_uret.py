# %% [markdown]
# # Sentetik sade veri üretimi (4. tur): modern kanun dili → sade Türkçe
#
# **Neden:** Gerçek veri (eski kanun → yeni kanun) modele eski terimleri bugünkü kanun diline çevirmeyi öğretiyor.
# Uygulamanın asıl işi ise bugünkü kanun dilini halkın anlayacağı Türkçeye çevirmek, ve bunun için internette
# gerçek paralel veri yok. Bu yüzden 17 altın çiftte model %96 kopyalıyor.
#
# **Bu defter ne yapar?**
# - **Girdi:** `modern_cumle_havuzu.csv`, bilgisayarda `python scripts/modern_cumle_havuzu.py` ile üretilir.
#   Kaynak cümleler **gerçek** kanun cümleleridir: 4721, 6098, 6100, 5237, 5271, 6102, 4857, 6502.
#   Test/doğrulama maddeleri, altın çiftlerin maddeleri, insan test setinin kaynak maddeleri
#   (`test_modern_kaynak.csv`) ve few-shot örneklerinin maddeleri havuza hiç alınmaz.
# - **Ortak kod:** İstem (`SISTEM_ISTEMI`, 8 few-shot örneği) `scripts/sade_ornekler.py`, filtreler
#   `scripts/sade_filtreler.py` dosyasından Drive üzerinden import edilir (testli tek kaynak:
#   `tests/test_sade_filtreler.py`). Spec: `.scratch/modern-sadelestirme-deneyi/spec.md`.
# - **Model:** Açık ağırlıklı ve çok dilli bir talimat modeli (Gemma 4, Apache 2.0) vLLM ile çalıştırılır.
#   Model, GPU belleğine göre otomatik seçilir (Hücre 3).
# - **Üretim:** Her cümle için `ADAY_SAYISI` (6) aday üretilir. İstem sürümü 3: hukuk terimleri aynen kalır,
#   özne/yön ve kapsam sözcükleri korunur (kalite denetiminde bulunan üç hata türü).
# - **Otomatik filtreler:**
#   * sayılar, süreler ve cezalar aynı kalmalı;
#   * olumsuzluk sayısı değişmemeli;
#   * uzunluk oranı 0,5–1,4 olmalı;
#   * okunabilirlik (Ateşman) en az +3 artmalı;
#   * kopya oranı en fazla 0,80 olmalı (madde/fıkra/bent atıfları sayılmaz) ve metin baştan uydurma olmamalı;
#   * kaynaktaki hukuk terimleri (intifa, zilyet, muaccel vb.) çıktıda da bulunmalı;
#   * çıktıda açıklama ya da biçimlendirme bulunmamalı;
#   * çıktılar tekrarsız olmalı.
#
#   Ardından **aynı model ikinci kez hakem olur**: 6 maddelik kontrol listesiyle (terim, özne/yön, kapsam,
#   koşul/sayı/ceza, olumsuzluk, yeni bilgi) her maddeyi gerekçeli yanıtlar ve `KARAR: EVET/HAYIR` yazar.
#   Bu denetimden geçemeyen aday atılır.
# - **Kalibrasyon (Hücre 5b):** Hakem önce elle işaretlenmiş 200 çiftte (`hakem_kalibrasyon.csv`) ölçülür.
#   `KALIBRASYON_YALNIZ = True` iken defter orada durur; sonuç iyiyse False yapıp üretime devam edin.
# - **Çıktı:** Drive'a `sentetik_modern_sade.csv`. Kaynak ve model sütunlarıyla etiketlidir; ayrıca madde
#   düzeyinde %10'luk bir doğrulama ayrımı içerir.
#
# - **Ek havuz:** `modern_cumle_havuzu_ek.csv` (`python scripts/modern_cumle_havuzu.py --ek-kanun-basina 1250`).
#   Ana havuz değişmez; ek havuzun adayları ayrı parça klasörüne üretilir, böylece ana havuzun hazır parçaları
#   yeniden kullanılır. Ek havuz dosyası yoksa yalnız ana havuz kullanılır.
#
# **Hazırlık:** Drive'da **MyDrive/hukuki_sadelestirme/** klasörüne yükleyin: `modern_cumle_havuzu.csv`,
# `modern_cumle_havuzu_ek.csv`, `test_modern_kaynak.csv`, `hakem_kalibrasyon.csv`, `scripts/sade_filtreler.py`,
# `scripts/sade_ornekler.py`.
# (Aynı dosyalar insan test seti taslağı için `colab_test_taslak_qwen.ipynb` defterinde de kullanılır.)
#
# **Çalışma zamanı:** GPU, tercihen A100. L4 ile de çalışır ama daha küçük bir model seçilir.
# Süre: ≈4.200 cümle × 6 aday + kontrol listeli hakem; A100'de yaklaşık 1–2 saat. Ana havuzun parçaları
# Drive'da hazırsa yalnız ek havuz (≈2.750 cümle) üretilir.

# %%
# Hücre 1: GPU
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %%
# Hücre 2: Kurulum. Yalnızca vLLM kurulur (Colab'ın pandas'ına dokunulmaz). Sonda çıkan kırmızı
# "dependency conflicts" uyarıları (google-colab, cudf, datasets vb.) bu defteri etkilemez; görmezden gelin.
# Kurulumdan sonra Çalışma zamanı → Oturumu yeniden başlat deyip Hücre 3'ten devam edin.
# Not: Bu oturumu eğitim defteri için KULLANMAYIN (vLLM huggingface-hub/transformers sürümlerini değiştirir);
# eğitim için yeni bir çalışma zamanı açın.
!pip install -q vllm

# %%
# Hücre 3: Ayarlar, Drive, ortak modüller, model seçimi
import os, sys, re, json, math, random
import numpy as np
import pandas as pd
import torch
from google.colab import drive

drive.mount("/content/drive")
D = "/content/drive/MyDrive/hukuki_sadelestirme"
sys.path.insert(0, D)                      # sade_filtreler.py ve sade_ornekler.py Drive'dan (tek kaynak)
from sade_filtreler import kontrol, kopya_orani, atesman, kucuk
from sade_ornekler import SISTEM_ISTEMI, ORNEKLER, FEW_SHOT_MADDELERI, HAKEM_ISTEMI, hakem_karari
HAVUZ = f"{D}/modern_cumle_havuzu.csv"
HAVUZ_EK = f"{D}/modern_cumle_havuzu_ek.csv"   # isteğe bağlı ek havuz (ana havuzla ayrık)
TEST_KAYNAK = f"{D}/test_modern_kaynak.csv"   # insan test setinin kaynak cümleleri: havuzda olmamalı
CIKTI = f"{D}/sentetik_modern_sade.csv"
HAM_CIKTI = f"{D}/sentetik_modern_ham.csv"     # filtre öncesi tüm adaylar (inceleme için)
KALIBRASYON = f"{D}/hakem_kalibrasyon.csv"    # elle işaretlenmiş 200 çift (kalite denetimi, istem sürümü 2)

bellek_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
if bellek_gb >= 70:          # A100 80GB / H100
    MODEL, QUANT = "google/gemma-4-26B-A4B-it", None
elif bellek_gb >= 35:        # A100 40GB: 26B MoE (yalnızca ~4B parametre aktif, hızlı) FP8 ağırlıkla
    MODEL, QUANT = "google/gemma-4-26B-A4B-it", "fp8"
else:                        # L4 24GB
    MODEL, QUANT = "google/gemma-4-12b-it", "fp8"
# İsterseniz elle değiştirin (ör. MODEL = "Qwen/Qwen3-14B"). Model Hugging Face'te "erişim izni" isterse:
# from huggingface_hub import login; login()
ADAY_SAYISI = 6   # Ana havuzun sürüm 3 parçaları 4 adayla üretildi; yeniden kullanılırlar, ek havuz 6 adayla üretilir
SICAKLIK = 0.7
SEED = 42
# İstemi, few-shot örneklerini, modeli ya da ADAY_SAYISI'nı değiştirince artırın: Hücre 7 tamamlanmış
# parçaları yeniden kullandığı için eski istemle üretilmiş parçalar yeni veriye karışmasın.
ISTEM_SURUMU = 3
HAKEM_MAX_TOKEN = 512   # 300'de 6/200 cevap gerekçe uzun olduğu için karar satırına ulaşmadan kesildi
KALIBRASYON_YALNIZ = False   # True: Hücre 5b'de hakem ölçülür ve defter durur (v3 kalibrasyonu: %62 yakalama, %14 haksız ret)
MIN_KABUL = 2500
print(f"GPU belleği: {bellek_gb:.0f} GB -> model: {MODEL} ({QUANT or 'bf16'})")

havuz = pd.read_csv(HAVUZ)
havuz_ek = pd.read_csv(HAVUZ_EK) if os.path.exists(HAVUZ_EK) else havuz.head(0)
print("Havuz:", len(havuz), "cümle | ek havuz:", len(havuz_ek), "cümle")
if set(havuz["original"]) & set(havuz_ek["original"]):
    raise SystemExit("Ek havuz ana havuzla çakışıyor. Ek havuzu `--ek-kanun-basina` ile yeniden üretin.")

# Sızıntı güvencesi: havuz, insan test seti ve few-shot maddeleri ayrık olmalı (modern_cumle_havuzu.py de denetler)
tum_havuz = pd.concat([havuz, havuz_ek])
havuz_maddeleri = set(zip(tum_havuz["kanun"].astype(int), tum_havuz["madde"].astype(int)))
if not os.path.exists(TEST_KAYNAK):
    raise SystemExit(f"{TEST_KAYNAK} yok. Önce bilgisayarda `python scripts/modern_cumle_havuzu.py` çalıştırıp yükleyin.")
test_k = pd.read_csv(TEST_KAYNAK)
test_maddeleri = set(zip(test_k["kanun"].astype(int), test_k["madde"].astype(int)))
cakisan = havuz_maddeleri & (test_maddeleri | FEW_SHOT_MADDELERI)
if cakisan:
    raise SystemExit(f"Havuz test/few-shot maddeleriyle çakışıyor: {sorted(cakisan)[:10]}. Havuzu yeniden üretin.")
print(f"Sızıntı yok: havuz ∩ (insan testi {len(test_maddeleri)} madde ∪ few-shot {len(FEW_SHOT_MADDELERI)} madde) = ∅")

# %%
# Hücre 4: İstem (few-shot). SISTEM_ISTEMI ve 8 örnek sade_ornekler.py'den gelir. Örneklerin maddeleri havuzda
# yoktur (Hücre 3 denetler); altın test çiftleri ve test maddeleri örnek olarak KULLANILMAZ.
ornek_kaynaklar = {o for o, _ in ORNEKLER}
havuz = havuz[~havuz["original"].isin(ornek_kaynaklar)].reset_index(drop=True)   # ek güvence
havuz_ek = havuz_ek[~havuz_ek["original"].isin(ornek_kaynaklar)].reset_index(drop=True)
print(f"Few-shot örneği: {len(ORNEKLER)} | üretilecek cümle: {len(havuz)} + ek {len(havuz_ek)}")

def sade_mesajlari(cumle):
    m = [{"role": "system", "content": SISTEM_ISTEMI}]
    for o, s in ORNEKLER:
        m += [{"role": "user", "content": f"Kanun metni: {o}"}, {"role": "assistant", "content": s}]
    m.append({"role": "user", "content": f"Kanun metni: {cumle}"})
    return m

# Hakem istemi (HAKEM_ISTEMI) ve cevap ayrıştırıcı (hakem_karari) sade_ornekler.py'den gelir.
def hakem(ciftler):
    """[(kaynak, sade), ...] -> (kararlar, ham cevaplar). Karar satırı okunamayan cevap ret sayılır."""
    cevap = llm_uret([[{"role": "user", "content": HAKEM_ISTEMI.format(a=a, b=b)}] for a, b in ciftler],
                     n=1, sicaklik=0.0, max_token=HAKEM_MAX_TOKEN)
    metin = [c[0] for c in cevap]
    return [hakem_karari(m) for m in metin], metin

# %%
# Hücre 5: Modeli yükle (vLLM)
from vllm import LLM, SamplingParams

llm_kw = dict(model=MODEL, max_model_len=2048, gpu_memory_utilization=0.90, seed=SEED)
if QUANT:
    llm_kw["quantization"] = QUANT
try:
    llm = LLM(**llm_kw, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0})   # yalnızca metin
except TypeError:
    llm = LLM(**llm_kw)
tok = llm.get_tokenizer()

def sohbet_metni(mesajlar):
    try:   # düşünme modu olan modellerde kapat
        return tok.apply_chat_template(mesajlar, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(mesajlar, tokenize=False, add_generation_prompt=True)

def llm_uret(mesaj_listesi, n=1, sicaklik=0.0, max_token=400):
    sp = SamplingParams(n=n, temperature=sicaklik, top_p=0.95 if sicaklik else 1.0, max_tokens=max_token, seed=SEED)
    cikti = llm.generate([sohbet_metni(m) for m in mesaj_listesi], sp)
    return [[c.text.strip() for c in o.outputs] for o in cikti]

print(llm_uret([sade_mesajlari(havuz["original"][0])])[0][0])

# %%
# Hücre 5b: Hakem kalibrasyonu. Kalite denetiminde elle işaretlenen 200 çift (hata = evet: anlam hatası var).
# Karşılaştırma tabanı, sürüm 2 hakemin aynı sette yaptığı: hataların 21/37'sini yakaladı (%57),
# doğru çiftlerin 29/163'ünü haksız reddetti (%18).
if not os.path.exists(KALIBRASYON):
    raise SystemExit(f"{KALIBRASYON} yok. Bilgisayardaki data/processed/hakem_kalibrasyon.csv dosyasını yükleyin.")
kal = pd.read_csv(KALIBRASYON)
kal["hakem"], kal["hakem_cevap"] = hakem(list(zip(kal["original"], kal["simplified"])))
hatali = kal["hata"] == "evet"
yakalanan = int((hatali & ~kal["hakem"]).sum())
haksiz = int((~hatali & ~kal["hakem"]).sum())
okunamayan = int(sum("karar" not in kucuk(c) for c in kal["hakem_cevap"]))
print(f"Hatalı çift yakalama : {yakalanan}/{int(hatali.sum())} (%{100 * yakalanan / hatali.sum():.0f}; sürüm 2: %57)")
print(f"Doğru çifte haksız ret: {haksiz}/{int((~hatali).sum())} (%{100 * haksiz / (~hatali).sum():.0f}; sürüm 2: %18)")
print(f"Karar satırı okunamayan cevap: {okunamayan}")
kal.to_csv(f"{D}/hakem_kalibrasyon_sonuc_v{ISTEM_SURUMU}.csv", index=False)
print("\nKaçırılan hatalar:")
for _, r in kal[hatali & kal["hakem"]].iterrows():
    print(f"- [{r['kanun']} md.{r['madde']}] {r['not']}")
if KALIBRASYON_YALNIZ:
    raise SystemExit("Kalibrasyon bitti (KALIBRASYON_YALNIZ = True). Sonuçları bana yapıştırın; "
                     "üretim için Hücre 3'te False yapıp yeniden çalıştırın.")

# %%
# Hücre 6: Otomatik filtreler. kontrol() sade_filtreler.py'den gelir (eşikler: kopya ≤ 0,80 atıf hariç,
# Ateşman ≥ +3, uzunluk 0,5–1,4, sayı ve olumsuzluk birebir, kaynaktaki hukuk terimleri hedefte de var — spec S26).
# Drive'daki dosya eskiyse aşağıdaki denetim durur.
import sade_filtreler
print(f"Eşikler: kopya ≤ {sade_filtreler.MAX_KOPYA}, Ateşman ≥ +{sade_filtreler.MIN_ATESMAN_KAZANCI}, "
      f"uzunluk {sade_filtreler.UZUNLUK_ARALIGI}")
assert kontrol("Fail iki yıldan beş yıla kadar hapis cezası ile cezalandırılır.",
               "Suçu işleyen kişiye üç yıldan beş yıla kadar hapis cezası verilir.") == sade_filtreler.RET_SAYI
assert kontrol("İşçi bu hakkı kullanamaz.", "İşçi bu hakkı kullanabilir.") == sade_filtreler.RET_OLUMSUZLUK
assert kontrol("İntifa hakkı sahibi malı özenle kullanmakla yükümlüdür.",
               "Kullanım hakkı olan kişi malı özenle kullanmak zorundadır.") == sade_filtreler.RET_TERIM
# İstemdeki 8 örneğin her biri filtreden geçmeli (spec adım 3); geçmeyen örnek LLM'e reddedilecek üslubu öğretir
basarisiz = [(kontrol(o, s), o[:60]) for o, s in ORNEKLER if kontrol(o, s)]
assert len(ORNEKLER) == 8 and not basarisiz, f"Filtreden geçmeyen few-shot örneği: {basarisiz}"
print(f"{len(ORNEKLER)} few-shot örneğinin hepsi filtreden geçti.")

# %%
# Hücre 7: Üretim (≈4.200 cümle × ADAY_SAYISI aday). Kesilirse tekrar çalıştırın: tamamlanan parçalar Drive'dan
# okunur. Parça klasörü ISTEM_SURUMU'ne göre ayrıdır; eski istemle üretilmiş parçalar kullanılmaz.
# Ana havuz ve ek havuz ayrı klasörlere üretilir: parça adları satır sırasına bağlı olduğundan ek havuzu ana
# havuzun sonuna eklemek, ana havuzun hazır son parçasının ek satırları atlamasına yol açardı.
PARCA = 500

def parcalari_uret(df, parca_dir, ad):
    os.makedirs(parca_dir, exist_ok=True)
    for bas in range(0, len(df), PARCA):
        yol = f"{parca_dir}/parca_{bas:05d}.csv"
        if os.path.exists(yol):
            continue
        dilim = df.iloc[bas:bas + PARCA]
        adaylar = llm_uret([sade_mesajlari(c) for c in dilim["original"]], n=ADAY_SAYISI, sicaklik=SICAKLIK)
        satir = []
        for (_, r), ad_listesi in zip(dilim.iterrows(), adaylar):
            for j, h in enumerate(ad_listesi):
                h = re.sub(r"\s+", " ", h).strip()
                satir.append({**r.to_dict(), "aday": j, "simplified": h, "red_nedeni": kontrol(r["original"], h)})
        pd.DataFrame(satir).to_csv(yol, index=False)
        print(f"{ad}: {bas + len(dilim)}/{len(df)} cümle")
    return [f"{parca_dir}/{f}" for f in sorted(os.listdir(parca_dir))]

parcalar = parcalari_uret(havuz, f"{D}/sentetik_parcalar_v{ISTEM_SURUMU}", "ana havuz")
if len(havuz_ek):
    parcalar += parcalari_uret(havuz_ek, f"{D}/sentetik_parcalar_v{ISTEM_SURUMU}_ek", "ek havuz")
ham = pd.concat([pd.read_csv(p) for p in parcalar], ignore_index=True)
ham["simplified"] = ham["simplified"].fillna("").astype(str)
# Ret nedeni her seferinde güncel filtreyle yeniden hesaplanır (parçalar eski sade_filtreler.py ile kaydedilmiş olabilir)
ham["red_nedeni"] = [kontrol(o, h) for o, h in zip(ham["original"], ham["simplified"])]
print("\nKural filtresi sonuçları (aday bazında):")
print(ham["red_nedeni"].replace("", "GEÇTİ").value_counts().to_string())

# %%
# Hücre 8: LLM hakem denetimi (anlam korunumu), en iyi adayı seçme, tekrarları atma
gecen = ham[ham["red_nedeni"] == ""].copy()
if gecen.empty:
    raise SystemExit("Hiçbir aday kural filtresinden geçmedi; Hücre 7'deki ret nedenlerini bana yapıştırın.")
gecen["hakem"], gecen["hakem_cevap"] = hakem(list(zip(gecen["original"], gecen["simplified"])))
ham.loc[gecen.index[~gecen["hakem"]], "red_nedeni"] = "hakem_anlam"
ham.loc[gecen.index, "hakem_cevap"] = gecen["hakem_cevap"]   # gerekçeler inceleme için ham dosyada
print(f"Hakem: {int(gecen['hakem'].sum())} aday geçti, {int((~gecen['hakem']).sum())} aday reddedildi")
gecen = gecen[gecen["hakem"]]

gecen["atesman_kazanc"] = [atesman(b) - atesman(a) for a, b in zip(gecen["original"], gecen["simplified"])]
gecen["kopya_orani"] = [kopya_orani(a, b) for a, b in zip(gecen["original"], gecen["simplified"])]
secilen = (gecen.sort_values("atesman_kazanc", ascending=False)
           .drop_duplicates("original").drop_duplicates("simplified"))

# Madde düzeyinde %10 doğrulama ayrımı (aynı maddenin cümleleri aynı kümede)
gr = (secilen["kanun"].astype(str) + ":" + secilen["madde"].astype(str))
uniq = sorted(gr.unique()); random.Random(SEED).shuffle(uniq)
dog = set(uniq[: max(1, len(uniq) // 10)])
secilen["kume"] = np.where(gr.isin(dog), "dogrulama", "egitim")
secilen["source"] = f"sentetik:{MODEL}"
secilen["kaynak_turu"] = "sentetik_modern"

sutun = ["original", "simplified", "source", "kaynak_turu", "kume", "kanun", "madde", "atesman_kazanc", "kopya_orani"]
secilen[sutun].to_csv(CIKTI, index=False)
ham.to_csv(HAM_CIKTI, index=False)
print(f"\nKaydedildi: {CIKTI} -> {len(secilen)} çift "
      f"(eğitim {int((secilen['kume'] == 'egitim').sum())}, doğrulama {int((secilen['kume'] == 'dogrulama').sum())})")
print(f"Kabul oranı: %{100 * secilen['original'].nunique() / ham['original'].nunique():.0f} | "
      f"ort. kopya %{100 * secilen['kopya_orani'].mean():.0f} | ort. Ateşman kazancı {secilen['atesman_kazanc'].mean():.1f}")
print(secilen.groupby("kanun").size().to_string())
n_egitim = int((secilen["kume"] == "egitim").sum())
if n_egitim < MIN_KABUL:
    print(f"\nUYARI: eğitim çifti {n_egitim} < {MIN_KABUL}. Ret nedenlerini (Hücre 7 ve hakem) bana yapıştırın.")

# %%
# Hücre 9: Rastgele 8 örnek (gözle kontrol edin; tuhaflık görürseniz bana yapıştırın)
for _, r in secilen.sample(min(8, len(secilen)), random_state=1).iterrows():
    print(f"\n[{r['kanun']} md. {r['madde']}]\nKANUN: {r['original']}\nSADE : {r['simplified']}")
