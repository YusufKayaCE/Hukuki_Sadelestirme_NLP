# %% [markdown]
# # Aşama 1: Üretici karşılaştırması (3 üretici × 2 hakem)
#
# **Neden:** İkinci kalite denetimi (istem sürümü 3, Gemma 4 26B-A4B hem üretici hem hakem) %8,5 anlam hatası
# verdi; hataların hepsi aynı modelin hakeminden geçti. Bu defter, hangi üreticinin en az hata yaptığını
# **aynı kural + hakem zinciriyle** ölçer. Spec: `.scratch/modern-sadelestirme-deneyi/spec.md` (S30–S33).
#
# **Akış:**
# 1. Havuzdan ~300 kaynak cümle (kanunlara eşit, madde başına tek cümle; elle işaretlenmiş maddeler hariç).
# 2. Her üretici her cümle için 4 aday üretir. İstem sürümü 4: önce `ÇÖZÜMLEME:` (hüküm çerçevesi), sonra `SADE:`.
# 3. Kural filtresi (`sade_filtreler.kontrol`: sayı, olumsuzluk, terim, kip, kapsam, kopya ≤ 0,80, Ateşman ...).
# 4. İki hakem (S31), farklı model aileleri: **çerçeve hakemi** (Qwen3-32B, düşünme açık; A ve B'nin hüküm
#    çerçevesini alan alan karşılaştırır) ve **liste hakemi** (Gemma 4; 6 maddelik kontrol listesi).
#    Kabul = kurallar + iki hakem de EVET. Her üretici en az bir başka aileden hakemle denetlenir.
# 5. Hakemler ayrıca `hakem_etiketli.csv` **geliştirme** bölümünde ölçülür (yakalama / haksız ret).
#    **Ayrılmış** bölüm bu defterde hiç kullanılmaz (S33: son hakem zinciri seçilince bir kez ölçülür).
# 6. Her üreticinin kabul ettiği çiftlerden 100'ü kör işaretleme dosyasına yazılır (üretici adı gizli).
#
# **Hazırlık:** Drive'da **MyDrive/hukuki_sadelestirme/** klasörüne yükleyin:
# `src/sade_filtreler.py`, `src/metrics.py`, `src/preprocessor.py`, `scripts/sade_ornekler.py`, `scripts/vllm_uret.py`,
# `data/processed/hakem_etiketli.csv`, `modern_cumle_havuzu.csv`, `modern_cumle_havuzu_ek.csv`.
# Gemma modelleri Hugging Face'te lisans onayı ister: Colab'da "Secrets" bölümüne `HF_TOKEN` ekleyin
# ve modelin sayfasında lisansı kabul edin.
#
# **Çalışma zamanı:** A100 80GB. Süre: model indirmeleri dahil yaklaşık 1,5–2,5 saat. Kesilirse yeniden
# çalıştırın: tamamlanmış model çağrıları Drive'daki `asama1/` klasöründen okunur.
#
# **Çıktılar (Drive):** `kalite_denetimi_uretici.csv` (işaretleyeceğiniz dosya), `kalite_denetimi_anahtar_uretici.csv`,
# `asama1/asama1_adaylar.csv` (tüm adaylar, ret nedenleri, hakem cevapları), `asama1/hakem_gelistirme.csv`.
# İşaretledikten sonra bilgisayarda: `python scripts/kalite_denetimi.py degerlendir --etiket uretici`.

# %%
# Hücre 1: GPU
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /root | tail -1

# %%
# Hücre 2: Kurulum. Kurulumdan sonra Çalışma zamanı → Oturumu yeniden başlat deyip Hücre 3'ten devam edin.
!pip install -q vllm

# %%
# Hücre 3: Ayarlar, Drive, ortak modüller, modeller
import os, sys, re, json, shlex, shutil, hashlib, subprocess
import numpy as np
import pandas as pd
from google.colab import drive

drive.mount("/content/drive")
D = "/content/drive/MyDrive/hukuki_sadelestirme"
A1 = f"{D}/asama1"
os.makedirs(A1, exist_ok=True)
sys.path.insert(0, D)
import sade_filtreler
from sade_filtreler import kontrol, kopya_orani, atesman
from sade_ornekler import (uretici_mesajlari, sade_ayikla, hakem_karari, HAKEM_ISTEMI, CERCEVE_HAKEM_ISTEMI)

if not hasattr(sade_filtreler, "kip_kaybi"):
    raise SystemExit("Drive'daki sade_filtreler.py eski (S32 kip/kapsam kuralları yok). Güncel dosyayı yükleyin.")
ISCI = f"{D}/vllm_uret.py"
if not os.path.exists(ISCI):
    raise SystemExit(f"{ISCI} yok. scripts/vllm_uret.py dosyasını yükleyin.")
try:   # Gemma için Hugging Face erişimi (Colab Secrets: HF_TOKEN)
    from google.colab import userdata
    os.environ.setdefault("HF_TOKEN", userdata.get("HF_TOKEN"))
except Exception:
    print("Uyarı: HF_TOKEN okunamadı; Gemma indirilemezse Colab Secrets'a ekleyin.")

SEED = 42
KANUN_BASINA = 38            # 8 kanun × 38 ≈ 300 kaynak cümle
ADAY_SAYISI = 4
ISARET_URETICI_BASINA = 100


def gemma4_yogun():
    """Hugging Face'teki en büyük yoğun (MoE/E-serisi olmayan) Gemma 4 talimat modeli."""
    try:
        from huggingface_hub import list_models
        adlar = [m.id for m in list_models(author="google", search="gemma-4")]
    except Exception as e:
        print("Hugging Face listesi alınamadı:", e)
        adlar = []
    print("Hugging Face'teki Gemma 4 modelleri:", adlar)
    boyut = lambda a: float(re.search(r"(\d+(?:\.\d+)?)b", a.lower()).group(1))
    yogun = [a for a in adlar if a.lower().endswith("-it") and re.search(r"\d+b", a.lower())
             and not re.search(r"-a\d+b|-e\d+b", a.lower())]
    if yogun:
        return max(yogun, key=boyut)
    print("UYARI: yoğun Gemma 4 bulunamadı; 26B-A4B (MoE) kullanılıyor. İsterseniz GEMMA'yı elle yazın.")
    return "google/gemma-4-26B-A4B-it"


GEMMA = gemma4_yogun()       # elle de yazabilirsiniz
QWEN3 = "Qwen/Qwen3-32B"

# Sıra önemli: hakem olarak kullanılmayan model (72B) önce çalışır ve dosyaları silinir (Colab diski sınırlı).
# quant: "fp8" = bf16 ağırlık yüklenirken FP8'e çevrilir; "" = checkpoint'in kendi biçimi (AWQ otomatik tanınır).
URETICILER = {
    "qwen25_72b": dict(model="Qwen/Qwen2.5-72B-Instruct-AWQ", quant=""),
    "qwen3_32b": dict(model=QWEN3, quant="fp8"),
    "gemma4": dict(model=GEMMA, quant="fp8"),
}
HAKEMLER = {   # S31: kabul = iki hakem de EVET
    "cerceve": dict(model=QWEN3, quant="fp8", dusunme=True, istem=CERCEVE_HAKEM_ISTEMI, max_token=6000),
    "liste": dict(model=GEMMA, quant="fp8", dusunme=False, istem=HAKEM_ISTEMI, max_token=600),
}
print("Üreticiler:", {k: v["model"] for k, v in URETICILER.items()})
print("Hakemler  :", {k: v["model"] for k, v in HAKEMLER.items()})

# %%
# Hücre 4: Kaynak cümleler ve hakem geliştirme seti
havuz = pd.concat([pd.read_csv(f"{D}/modern_cumle_havuzu.csv"),
                   pd.read_csv(f"{D}/modern_cumle_havuzu_ek.csv")], ignore_index=True)
etiketli = pd.read_csv(f"{D}/hakem_etiketli.csv")
gelistirme = etiketli[etiketli["bolum"] == "gelistirme"].reset_index(drop=True)   # ayrılmış bölüm KULLANILMAZ
print(f"Geliştirme seti: {len(gelistirme)} çift ({int((gelistirme['hata'] == 'evet').sum())} hatalı)")

KAYNAK = f"{A1}/kaynaklar.csv"
if os.path.exists(KAYNAK):   # yeniden çalıştırmada aynı kaynaklar
    kaynak = pd.read_csv(KAYNAK)
else:
    isaretli = set(zip(etiketli["kanun"], etiketli["madde"]))
    uygun = havuz[[(k, m) not in isaretli for k, m in zip(havuz["kanun"], havuz["madde"])]]
    kaynak = (uygun.sample(frac=1.0, random_state=SEED).drop_duplicates(["kanun", "madde"])
              .groupby("kanun").head(KANUN_BASINA).reset_index(drop=True))
    kaynak.insert(0, "kaynak_id", [f"k{i:04d}" for i in range(len(kaynak))])
    kaynak.to_csv(KAYNAK, index=False)
print(f"Kaynak cümle: {len(kaynak)}")
print(kaynak["kanun"].value_counts().sort_index().to_string())

# %%
# Hücre 5: Model çağırma yardımcıları. Her çağrı ayrı süreçte (GPU belleği her modelden sonra boşalır).
# Çıktı adı girdinin ve parametrelerin özetinden türetilir: girdi değişirse eski sonuç kullanılmaz.
def jsonl_yaz(yol, satirlar):
    with open(yol, "w", encoding="utf-8") as f:
        for s in satirlar:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def calistir(etiket, model, quant, satirlar, n=1, sicaklik=0.0, max_token=1200, max_model_len=8192, dusunme=False):
    govde = "\n".join(json.dumps(s, ensure_ascii=False) for s in satirlar)
    ozet = hashlib.sha256(f"{model}|{quant}|{n}|{sicaklik}|{max_token}|{dusunme}|{govde}".encode()).hexdigest()[:10]
    girdi, cikti = f"{A1}/{etiket}_{ozet}_girdi.jsonl", f"{A1}/{etiket}_{ozet}.jsonl"
    if not os.path.exists(cikti):
        jsonl_yaz(girdi, satirlar)
        arg = [sys.executable, ISCI, "--model", model, "--girdi", girdi, "--cikti", cikti, "--n", str(n),
               "--sicaklik", str(sicaklik), "--max-token", str(max_token), "--max-model-len", str(max_model_len)]
        if quant:
            arg += ["--quant", quant]
        if dusunme:
            arg.append("--dusunme")
        komut = " ".join(shlex.quote(a) for a in arg)
        print(f"\n>>> {etiket}: {model} ({len(satirlar)} istem)")
        try:
            get_ipython().system(komut)          # Colab: çıktı canlı görünür
        except NameError:                        # IPython dışında (duman testi)
            subprocess.run(arg, check=True)
        if not os.path.exists(cikti):
            raise SystemExit(f"{model} çalışmadı ({etiket}). Yukarıdaki hata çıktısını bana yapıştırın.")
    with open(cikti, encoding="utf-8") as f:
        return {r["id"]: r["ciktilar"] for r in map(json.loads, f) if r}


def onbellek_sil(model):
    yol = os.path.expanduser(f"~/.cache/huggingface/hub/models--{model.replace('/', '--')}")
    if os.path.isdir(yol):
        shutil.rmtree(yol, ignore_errors=True)
        print(f"Disk: {model} dosyaları silindi")

# %%
# Hücre 6: Üretim (3 üretici × kaynak × 4 aday) ve kural filtresi
hakem_modelleri = {h["model"] for h in HAKEMLER.values()}
mesajlar = [{"id": r.kaynak_id, "mesajlar": uretici_mesajlari(r.original)} for r in kaynak.itertuples()]
satir = []
for ad, ayar in URETICILER.items():
    sonuc = calistir(f"uret_{ad}", ayar["model"], ayar["quant"], mesajlar, n=ADAY_SAYISI, sicaklik=0.7,
                     max_token=1200)
    if ayar["model"] not in hakem_modelleri:
        onbellek_sil(ayar["model"])
    for r in kaynak.itertuples():
        for j, ham in enumerate(sonuc[r.kaynak_id]):
            s = sade_ayikla(ham)
            satir.append(dict(uretici=ad, kaynak_id=r.kaynak_id, kanun=r.kanun, madde=r.madde,
                              original=r.original, aday=j, ham_cevap=ham, simplified=s,
                              red_nedeni=kontrol(r.original, s)))
aday = pd.DataFrame(satir)
print("\nKural filtresi (aday bazında):")
print(pd.crosstab(aday["red_nedeni"].replace("", "GEÇTİ"), aday["uretici"], margins=True).to_string())
print("\n'SADE:' satırı bulunamayan aday:", aday[aday["simplified"] == ""].groupby("uretici").size().to_dict())

# %%
# Hücre 7: Hakemler. Kurallardan geçen tüm adaylar + geliştirme setinin çiftleri, iki hakemle.
gecen = aday[aday["red_nedeni"] == ""]
ciftler = (pd.concat([gecen[["original", "simplified"]], gelistirme[["original", "simplified"]]])
           .drop_duplicates().reset_index(drop=True))
ciftler["cid"] = [f"c{i:05d}" for i in range(len(ciftler))]
print(f"Hakeme giden çift: {len(ciftler)} (adaylardan {gecen[['original', 'simplified']].drop_duplicates().shape[0]})")
for ad, h in HAKEMLER.items():
    istemler = [{"id": c.cid, "mesajlar": [{"role": "user", "content": h["istem"].format(a=c.original, b=c.simplified)}]}
                for c in ciftler.itertuples()]
    s = calistir(f"hakem_{ad}", h["model"], h["quant"], istemler, max_token=h["max_token"], dusunme=h["dusunme"])
    ciftler[f"{ad}_cevap"] = ciftler["cid"].map(lambda i: s[i][0])
    ciftler[ad] = ciftler[f"{ad}_cevap"].map(hakem_karari)
    okunamayan = int((~ciftler[f"{ad}_cevap"].str.contains(r"(?i)karar")).sum())
    print(f"{ad}: {int(ciftler[ad].sum())} EVET / {int((~ciftler[ad]).sum())} HAYIR | karar satırı yok: {okunamayan}")
ciftler["iki_hakem"] = ciftler[list(HAKEMLER)].all(axis=1)

# %%
# Hücre 8: Hakemlerin geliştirme setindeki başarısı (S33). Zincir = kurallar + iki hakem.
gel = gelistirme.merge(ciftler, on=["original", "simplified"], how="left")
gel["kural"] = [kontrol(o, s) for o, s in zip(gel["original"], gel["simplified"])]
gel["zincir"] = (gel["kural"] == "") & gel["iki_hakem"]
hatali = gel["hata"] == "evet"
print(f"Geliştirme: {int(hatali.sum())} hatalı / {int((~hatali).sum())} doğru çift")
for ad in list(HAKEMLER) + ["iki_hakem", "zincir"]:
    yakalama = int((hatali & ~gel[ad]).sum())
    haksiz = int((~hatali & ~gel[ad]).sum())
    print(f"  {ad:10s} hata yakalama {yakalama}/{int(hatali.sum())} (%{100 * yakalama / hatali.sum():.0f}) | "
          f"doğruya haksız ret {haksiz}/{int((~hatali).sum())} (%{100 * haksiz / (~hatali).sum():.0f})")
print("Karşılaştırma (sürüm 3 Gemma hakemi, v2 seti): yakalama %62, haksız ret %14")
print("\nZincirin kaçırdığı hatalar:")
for _, r in gel[hatali & gel["zincir"]].iterrows():
    print(f"- [{r['kaynak_set']} {r['kaynak_id']}] {r['kanun']} md.{r['madde']}: {r['not']}")
gel.to_csv(f"{A1}/hakem_gelistirme.csv", index=False)

# %%
# Hücre 9: Üretici başına kabul ve seçim (kaynak başına Ateşman kazancı en yüksek kabul edilen aday)
aday = aday.merge(ciftler[["original", "simplified", "iki_hakem"] + list(HAKEMLER)],
                  on=["original", "simplified"], how="left")
aday["kabul"] = (aday["red_nedeni"] == "") & aday["iki_hakem"].eq(True)
aday["atesman_kazanc"] = [atesman(b) - atesman(a) for a, b in zip(aday["original"], aday["simplified"])]
aday["kopya_orani"] = [kopya_orani(a, b) for a, b in zip(aday["original"], aday["simplified"])]
aday.to_csv(f"{A1}/asama1_adaylar.csv", index=False)
secilen = (aday[aday["kabul"]].sort_values("atesman_kazanc", ascending=False)
           .drop_duplicates(["uretici", "kaynak_id"]))
ozet = pd.DataFrame({
    "kaynak_kabul_%": (100 * secilen.groupby("uretici")["kaynak_id"].nunique() / len(kaynak)).round(1),
    "kurallardan_gecen_aday_%": (100 * aday.groupby("uretici")["red_nedeni"].apply(lambda s: (s == "").mean())).round(1),
    "hakem_ret_%": (100 * aday[aday["red_nedeni"] == ""].groupby("uretici")["kabul"].apply(lambda s: 1 - s.mean())).round(1),
    "ort_kopya": secilen.groupby("uretici")["kopya_orani"].mean().round(2),
    "ort_atesman_kazanc": secilen.groupby("uretici")["atesman_kazanc"].mean().round(1),
})
print(ozet.to_string())

# %%
# Hücre 10: Kör işaretleme dosyası. Her üreticiden 100 kabul edilmiş çift; kaynaklar aynı rastgele sırayla
# seçilir (üreticiler çoğunlukla aynı cümleler üzerinde karşılaştırılır). Üretici adı yalnız anahtar dosyasında.
DENETIM = f"{D}/kalite_denetimi_uretici.csv"
ANAHTAR = f"{D}/kalite_denetimi_anahtar_uretici.csv"
if os.path.exists(DENETIM):
    raise SystemExit(f"{DENETIM} zaten var; işaretlemeniz silinmesin diye yazılmadı. Bilerek yenilemek için silin.")
sira = {k: i for i, k in enumerate(kaynak["kaynak_id"].sample(frac=1.0, random_state=SEED))}
isaret = (secilen.assign(_s=secilen["kaynak_id"].map(sira)).sort_values("_s")
          .groupby("uretici").head(ISARET_URETICI_BASINA))
eksik = {u: n for u, n in isaret["uretici"].value_counts().items() if n < ISARET_URETICI_BASINA}
if eksik:
    print("UYARI: 100'den az kabul edilmiş çifti olan üretici:", eksik)
isaret = isaret.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
isaret.insert(0, "id", range(1, len(isaret) + 1))
isaret["hata"], isaret["not"] = "", ""
isaret[["id", "kanun", "madde", "original", "simplified", "hata", "not"]].to_csv(DENETIM, index=False, encoding="utf-8-sig")
isaret.assign(grup="kabul", red_nedeni="")[["id", "grup", "red_nedeni", "kanun", "madde", "uretici", "kopya_orani"]] \
    .to_csv(ANAHTAR, index=False)
print(f"Yazıldı: {DENETIM} ({len(isaret)} satır) ve anahtar. Aynı kaynaktan birden çok üreticinin çifti: "
      f"{int((isaret['original'].value_counts() > 1).sum())} kaynak")
print("Bilgisayara data/processed/ altına indirin, işaretleyin, sonra: "
      "python scripts/kalite_denetimi.py degerlendir --etiket uretici")
