# %% [markdown]
# # İnsan test seti taslağı: modern kanun dili → sade Türkçe (Qwen3-14B)
#
# **Neden:** Altın test seti 17 çift (95% CI ±6,7); iki deneyi ayırt etmeye yetmiyor. Bu defter ~128 gerçek modern
# kanun cümlesi için **taslak** sadeleştirme üretir. Taslakları siz düzeltip onaylarsınız; onaylanan en az 100 çift
# `test_modern_insan.csv` olarak dondurulur (spec: `.scratch/modern-sadelestirme-deneyi/spec.md`, S3 ve S18).
#
# **Neden Qwen?** Eğitim verisi Gemma 4 ile üretilecek. Test taslağı farklı bir model ailesinden gelirse, test
# referansları eğitim verisinin üslubunu taşımaz. Aynı nedenle sentetik defterin few-shot örnekleri burada
# varsayılan olarak **kullanılmaz** (`FEW_SHOT = False`); yalnızca kurallar verilir.
#
# **Hazırlık (bilgisayarınızda):**
# 1. `python scripts/modern_cumle_havuzu.py` → `data/processed/test_modern_kaynak.csv`
# 2. Drive'da **MyDrive/hukuki_sadelestirme/** klasörüne yükleyin:
#    `test_modern_kaynak.csv`, `scripts/sade_filtreler.py`, `scripts/sade_ornekler.py`
#
# **Akış:** Hücre 1–6 taslak üretir → `test_modern_taslak.csv` dosyasını düzeltirsiniz (Hücre 7'deki talimat) →
# Hücre 8 onaylanan çiftleri dondurur.
#
# **Çalışma zamanı:** A100 (40 veya 80 GB). Süre ≈ 5–10 dk. Bu oturumu eğitim defteri için kullanmayın
# (vLLM, transformers sürümünü değiştirir).

# %%
# Hücre 1: GPU
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %%
# Hücre 2: Kurulum. Bittikten sonra Çalışma zamanı → Oturumu yeniden başlat, sonra Hücre 3'ten devam edin.
!pip install -q vllm

# %%
# Hücre 3: Ayarlar, Drive, ortak filtreler
import os, sys, re, hashlib
import pandas as pd
import torch
from google.colab import drive

drive.mount("/content/drive")
D = "/content/drive/MyDrive/hukuki_sadelestirme"
sys.path.insert(0, D)                      # sade_filtreler.py ve sade_ornekler.py Drive'dan (tek kaynak)
from sade_filtreler import ANLAM_RISKI_RETLERI, kontrol, kucuk, atesman
from sade_ornekler import ORNEKLER, SISTEM_ISTEMI

KAYNAK = f"{D}/test_modern_kaynak.csv"
TASLAK = f"{D}/test_modern_taslak.csv"
DUZELTILMIS = f"{D}/test_modern_taslak_duzeltilmis.csv"   # sizin düzelttiğiniz dosya (Hücre 7)
INSAN = f"{D}/test_modern_insan.csv"                       # dondurulmuş test seti (Hücre 8)

MODEL = "Qwen/Qwen3-14B"
bellek_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0  # Hücre 8 GPU'suz da çalışır
QUANT = None if bellek_gb >= 70 else "fp8"   # A100 40GB'da fp8 ağırlık; 80GB'da bf16
FEW_SHOT = False
ADAY_SAYISI = 2
SICAKLIK = 0.7
SEED = 42
MIN_ONAY = 100

kaynak = pd.read_csv(KAYNAK)
print(f"GPU: {bellek_gb:.0f} GB -> {MODEL} ({QUANT or 'bf16'}) | kaynak cümle: {len(kaynak)}")
print(kaynak.groupby("kanun").size().to_string())

# %%
# Hücre 4: İstem (sentetik defterle aynı kurallar; few-shot varsayılan kapalı)
# SISTEM_ISTEMI: sade_ornekler.py (sentetik defterle aynı kurallar)


def mesajlar(cumle):
    m = [{"role": "system", "content": SISTEM_ISTEMI}]
    if FEW_SHOT:
        for o, s in ORNEKLER:
            m += [{"role": "user", "content": f"Kanun metni: {o}"}, {"role": "assistant", "content": s}]
    m.append({"role": "user", "content": f"Kanun metni: {cumle}"})
    return m

# %%
# Hücre 5: Model (vLLM). Qwen3'ün düşünme modu kapatılır (enable_thinking=False).
from vllm import LLM, SamplingParams

llm_kw = dict(model=MODEL, max_model_len=2048, gpu_memory_utilization=0.90, seed=SEED)
if QUANT:
    llm_kw["quantization"] = QUANT
llm = LLM(**llm_kw)
tok = llm.get_tokenizer()


def sohbet_metni(m):
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def temizle(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)   # düşünme bloğu sızarsa
    return re.sub(r"\s+", " ", t).strip()


sp = SamplingParams(n=ADAY_SAYISI, temperature=SICAKLIK, top_p=0.95, max_tokens=400, seed=SEED)
print(temizle(llm.generate([sohbet_metni(mesajlar(kaynak["original"][0]))], sp)[0].outputs[0].text))

# %%
# Hücre 6: Taslak üretimi. Her cümle için ADAY_SAYISI aday; filtreden geçen ve Ateşman kazancı en yüksek aday
# "taslak", diğeri "alternatif" olur. Filtre sonucu yalnızca uyarıdır; karar sizindir.
if os.path.exists(TASLAK):
    raise SystemExit(f"{TASLAK} zaten var; üzerine yazılmadı. Bilerek yeniden üretmek için dosyayı silin.")
cikti = llm.generate([sohbet_metni(mesajlar(c)) for c in kaynak["original"]], sp)
satirlar = []
for (_, r), o in zip(kaynak.iterrows(), cikti):
    adaylar = [temizle(c.text) for c in o.outputs]
    puan = lambda h: (kontrol(r["original"], h) == "", atesman(h) - atesman(r["original"]))
    adaylar.sort(key=puan, reverse=True)
    taslak, alternatif = adaylar[0], (adaylar[1] if len(adaylar) > 1 else "")
    satirlar.append({
        "original": r["original"], "kanun": r["kanun"], "madde": r["madde"], "zorluk": r["zorluk"],
        "taslak": taslak, "taslak_uyari": kontrol(r["original"], taslak) or "",
        "alternatif": alternatif, "alternatif_uyari": kontrol(r["original"], alternatif) if alternatif else "",
        "simplified": taslak,     # düzelteceğiniz sütun (taslakla başlar)
        "onay": "",               # EVET yazın
        "not": "",
    })
taslak_df = pd.DataFrame(satirlar)
taslak_df.to_csv(TASLAK, index=False)
print(f"Kaydedildi: {TASLAK} ({len(taslak_df)} satır)")
print("Taslak filtre uyarıları:\n" + taslak_df["taslak_uyari"].replace("", "GEÇTİ").value_counts().to_string())

# %% [markdown]
# ## Hücre 7: Düzeltme talimatı (elle)
#
# 1. `test_modern_taslak.csv` dosyasını Google Sheets ile açın (Drive'da çift tıklayın).
# 2. Her satırda `original` ile `simplified` sütununu karşılaştırın ve `simplified` sütununu düzeltin:
#    - Anlam **aynen** korunmalı: koşul, istisna, süre, sayı, ceza, madde atıfları, olumsuzluk.
#    - Gerekirse `alternatif` sütunundaki adaydan yararlanın.
#    - `taslak_uyari` doluysa (ör. `sayi`, `olumsuzluk`) o satıra özellikle dikkat edin.
# 3. Kabul ettiğiniz satırın `onay` sütununa `EVET` yazın. Kurtarılamayan satırı boş bırakın ya da `HAYIR` yazın.
# 4. Dosyayı **CSV olarak** `test_modern_taslak_duzeltilmis.csv` adıyla aynı klasöre kaydedin
#    (Dosya → İndir → CSV, sonra Drive'a yükleyin).
#
# En az 100 satır onaylanmalı. Sonra Hücre 3'ü ve Hücre 8'i çalıştırın (model yüklemeye gerek yok).

# %%
# Hücre 8: Dondurma. Onaylanan çiftler test_modern_insan.csv'ye yazılır ve SHA-256 özeti kaydedilir.
# Dosya bir kez dondurulduktan sonra yeniden yazılmaz; değişiklik gerekirse yeni ad (ör. _v2) kullanın.
if os.path.exists(INSAN):
    raise SystemExit(f"{INSAN} zaten dondurulmuş; üzerine yazılmaz. Değişiklik için yeni sürüm adı kullanın.")
if not os.path.exists(DUZELTILMIS):
    raise SystemExit(f"{DUZELTILMIS} yok. Önce Hücre 7'deki talimatla taslağı düzeltip bu adla kaydedin.")
duz = pd.read_csv(DUZELTILMIS, dtype=str).fillna("")
onayli = duz[duz["onay"].map(lambda s: kucuk(s).strip() == "evet")].copy()
onayli["simplified"] = onayli["simplified"].str.strip()
onayli = onayli[onayli["simplified"] != ""]
print(f"Onaylı: {len(onayli)} / {len(duz)}")
if len(onayli) < MIN_ONAY:
    raise SystemExit(f"En az {MIN_ONAY} onaylı çift gerekli; {len(onayli)} var.")

# Anlam güvenliği: sayı ya da olumsuzluk uyuşmazlığı büyük olasılıkla düzeltme hatasıdır.
# Bilerek kabul ettiğiniz satırın `not` sütununa "BILEREK" yazın; yoksa dondurma durur.
onayli["uyari"] = [kontrol(o, s) for o, s in zip(onayli["original"], onayli["simplified"])]
bilerek = onayli["not"].map(lambda s: kucuk(s).strip() == "bilerek")   # BILEREK / BİLEREK / bilerek
riskli = onayli[onayli["uyari"].isin(ANLAM_RISKI_RETLERI) & ~bilerek]
if len(riskli):
    print(riskli[["original", "simplified", "uyari"]].to_string())
    raise SystemExit(f"{len(riskli)} satırda sayı/olumsuzluk/biçim uyuşmazlığı var. Düzeltin ya da `not`=BILEREK yazın.")
print("Bilgi amaçlı filtre sonuçları (kopya/okunabilirlik uyarıları dondurmayı durdurmaz):")
print(onayli["uyari"].replace("", "GEÇTİ").value_counts().to_string())

onayli["test_turu"] = "insan_modern"
onayli["source"] = f"insan_onayli:{MODEL}_taslak"
onayli[["original", "simplified", "source", "test_turu", "kanun", "madde", "zorluk"]].to_csv(INSAN, index=False)
ozet = hashlib.sha256(open(INSAN, "rb").read()).hexdigest()
with open(INSAN + ".sha256", "w") as f:
    f.write(ozet + "\n")
print(f"Donduruldu: {INSAN} ({len(onayli)} çift)\nSHA-256: {ozet}")
print(onayli.groupby("kanun").size().to_string())
print("Bu iki dosyayı bilgisayarınızda data/processed/ altına da kopyalayın: test_modern_insan.csv, test_modern_insan.csv.sha256")
