# %% [markdown]
# # Aşama 2: Çerçeve hakemi ayarı (geliştirme seti)
#
# **Neden:** Aşama 1'de çerçeve hakemi (Qwen3-32B, istem v1) geliştirme setindeki hataların %82'sini yakaladı
# ama doğru çiftlerin %40'ını reddetti. Gerekçelerin çoğu sade eşanlamlıyı "terim farkı" saymaktı
# (tescil → kayıt, hükümsüz → geçersiz). Haksız ret yalnız verim kaybı değil: zor cümleler elenir, veri
# kopyaya yakın çiftlere kayar. Spec: `.scratch/modern-sadelestirme-deneyi/spec.md` (S33, S34).
#
# **Bu defter:** Çerçeve hakemini üç varyantla, örneklemeli (sıcaklık 0,6; Qwen3 düşünme modunda
# açgözlü çözümleme önermiyor) çalıştırır ve oylama eşiklerini karşılaştırır:
# - `v1_ornek`: Aşama 1 istemi, 3 örneklem (istem etkisini örneklem etkisinden ayırmak için)
# - `v2`: SONUÇ şartlı istem (`CERCEVE_HAKEM_ISTEMI_V2`), 3 örneklem
# - `v3`: ROLLER + ÖĞELER adımlı istem (`CERCEVE_HAKEM_ISTEMI_V3`, spec S36), 5 örneklem
# - `g2`, `g3`: aynı v2/v3 istemleri, ikinci hakem modeli **gpt-oss-120b** (farklı aile, akıl yürütme "high"),
#   5 örneklem, sıcaklık 1,0 (OpenAI önerisi). Neden: eşit örneklemde v3, v2'den iyi değil (spec S37); Qwen3-32B
#   istemle aşılamayan bir tavanda görünüyor.
# Qwen3 sonuçları Drive önbelleğinden okunur (girdi değişmedikçe yeniden çalışmaz).
#
# Liste hakemi (Gemma) değişmez; sonuçları Aşama 1'den okunur, eksik çiftler için çalıştırılır.
# Ölçüm yalnız **geliştirme** bölümünde. **Ayrılmış** bölüm burada da kullanılmaz.
#
# **Hazırlık:** Drive'da **MyDrive/hukuki_sadelestirme/** klasörüne güncel dosyaları yükleyin:
# `scripts/sade_filtreler.py`, `scripts/sade_ornekler.py`, `scripts/vllm_uret.py`,
# `data/processed/hakem_etiketli.csv` (etiket hakemliğinden sonra yeniden üretilmiş).
# `asama1/` klasörü Aşama 1'den Drive'da duruyor olmalı.
#
# **Süre:** Qwen3 önbellekte; geliştirme için yalnız gpt-oss çalışır (indirme ~65 GB + iki istem), tahmin 2–4 saat.
# Hücre 6 önce 4 çiftlik bir deneme yapar, ayrıştırma bozuksa durur. Ölçülen: g2 640 çift × 5 = 4 sa 46 dk,
# g3 = 7 sa 49 dk (A100). Hücre 10 dış üretim çiftlerini (Drive'da `harici/harici_v2.csv`) yalnız Gemma liste
# hakemiyle oylar (çerçeve hakemi Gemini, ayrı defter); parça parça önbelleğe yazılır.

# %%
# Hücre 1: GPU
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /root | tail -1

# %%
# Hücre 2: Kurulum. Kurulumdan sonra Çalışma zamanı → Oturumu yeniden başlat deyip Hücre 3'ten devam edin.
!pip install -q vllm

# %%
# Hücre 3: Ayarlar
import os, sys, re, json, shlex, hashlib, subprocess
import numpy as np
import pandas as pd
from google.colab import drive

drive.mount("/content/drive")
D = "/content/drive/MyDrive/hukuki_sadelestirme"
A1, A2 = f"{D}/asama1", f"{D}/asama2"
os.makedirs(A2, exist_ok=True)
sys.path.insert(0, D)
import sade_ornekler
from sade_filtreler import kontrol
from sade_ornekler import hakem_karari, hakem_oyu, HAKEM_ISTEMI, CERCEVE_HAKEM_ISTEMI

ISCI = f"{D}/vllm_uret.py"
if not hasattr(sade_ornekler, "CERCEVE_HAKEM_ISTEMI_V3") or "--harmony" not in open(ISCI, encoding="utf-8").read():
    raise SystemExit("Drive'daki sade_ornekler.py / vllm_uret.py eski. Güncel dosyaları yükleyin.")
for f in [f"{A1}/asama1_adaylar.csv", f"{A1}/hakem_gelistirme.csv"]:
    if not os.path.exists(f):
        raise SystemExit(f"{f} yok (Aşama 1 çıktısı).")
try:
    from google.colab import userdata
    os.environ.setdefault("HF_TOKEN", userdata.get("HF_TOKEN"))
except Exception:
    print("Uyarı: HF_TOKEN okunamadı; Gemma indirilemezse Colab Secrets'a ekleyin.")

QWEN3 = "Qwen/Qwen3-32B"
GPTOSS = "openai/gpt-oss-120b"           # MXFP4 ağırlık (~63 GB), ek nicemleme yok
GEMMA = "google/gemma-4-31B-it"          # Aşama 1'de seçilen yoğun model
ADAYLARDA_OLC = True                     # Aşama 1 adaylarında da çalıştır (verim tahmini)
ADAY_URETICILERI = ["gemma4"]            # Aşama 1 kararı: üretici Gemma 4 31B (kör denetim 3/95, Qwen'ler 28/200)
# n = her çifte bağımsız hakem cevabı. Qwen3 ayarları önceki çalıştırmalarla AYNI kalmalı (önbellek).
_QWEN = dict(model=QWEN3, quant="fp8", sicaklik=0.6, dusunme=True)
_OSS = dict(model=GPTOSS, quant="", sicaklik=1.0, harmony=True, akil="high", n=5, max_token=12000,
            max_model_len=16384, gpu_bellek=0.92)
VARYANTLAR = {
    "v1_ornek": dict(_QWEN, istem=CERCEVE_HAKEM_ISTEMI, n=3, max_token=7000, max_model_len=10240),
    "v2": dict(_QWEN, istem=sade_ornekler.CERCEVE_HAKEM_ISTEMI_V2, n=3, max_token=7000, max_model_len=10240),
    "v3": dict(_QWEN, istem=sade_ornekler.CERCEVE_HAKEM_ISTEMI_V3, n=5, max_token=9000, max_model_len=12288),
    "g2": dict(_OSS, istem=sade_ornekler.CERCEVE_HAKEM_ISTEMI_V2),
    "g3": dict(_OSS, istem=sade_ornekler.CERCEVE_HAKEM_ISTEMI_V3),
}
# "tek" = yalnız ilk örneklem; "hayir>=k" = en az k örneklem HAYIR derse ret
ESIKLER = {ad: {"tek": None, **{f"hayir>={k}": k for k in range(1, v["n"] + 1)}} for ad, v in VARYANTLAR.items()}
# İki hakemin ikisinden de geçmeli (biri reddederse ret)
BIRLESIK = [("v2|hayir>=1", "g2|hayir>=1"), ("v2|hayir>=1", "g3|hayir>=1"), ("v3|hayir>=1", "g3|hayir>=1"),
            ("v2|hayir>=1", "g2|hayir>=2"), ("v2|hayir>=1", "g3|hayir>=2"), ("v3|hayir>=2", "g3|hayir>=2")]

# %%
# Hücre 4: Veriler
etiketli = pd.read_csv(f"{D}/hakem_etiketli.csv", keep_default_na=False)
gel = etiketli[etiketli["bolum"] == "gelistirme"].reset_index(drop=True)   # ayrılmış bölüm KULLANILMAZ
if "ilk_hata" in gel:
    degisen = gel[gel["hata"] != gel["ilk_hata"]]
    print(f"Hakemlikle değişen etiket: {len(degisen)}")
a1 = pd.read_csv(f"{A1}/hakem_gelistirme.csv", keep_default_na=False)
a1 = a1[["original", "simplified", "cerceve"]].rename(columns={"cerceve": "cerceve_a1"})
a1["cerceve_a1"] = a1["cerceve_a1"].astype(str).eq("True")
gel = gel.merge(a1.drop_duplicates(["original", "simplified"]), on=["original", "simplified"], how="left")
gel.loc[gel["kaynak_set"] == "a1", "cerceve_a1"] = True   # Aşama 1 işaretlemesi: v1 zincirinden geçmiş çiftler
gel["kural"] = [kontrol(o, s) for o, s in zip(gel["original"], gel["simplified"])]
print("Geliştirme (kaynak_set × hata):")
print(pd.crosstab(gel["kaynak_set"], gel["hata"]).to_string())

aday = pd.read_csv(f"{A1}/asama1_adaylar.csv", keep_default_na=False)
aday["kural"] = [kontrol(o, s) for o, s in zip(aday["original"], aday["simplified"])]   # güncel kurallar
print(f"Aşama 1 adayı: {len(aday)} | güncel kurallardan geçen: {int((aday['kural'] == '').sum())} "
      f"(Aşama 1'de {int((aday['red_nedeni'] == '').sum())})")

ciftler = gel[["original", "simplified"]]
if ADAYLARDA_OLC:
    secili = aday[(aday["kural"] == "") & aday["uretici"].isin(ADAY_URETICILERI)]
    ciftler = pd.concat([ciftler, secili[["original", "simplified"]]])
ciftler = ciftler.drop_duplicates().reset_index(drop=True)
ciftler["cid"] = [f"c{i:05d}" for i in range(len(ciftler))]
print(f"Hakeme giden çift: {len(ciftler)}")

# %%
# Hücre 5: Model çağırma (Aşama 1 ile aynı; her model ayrı süreçte, çıktı adı girdi özetinden)
def jsonl_yaz(yol, satirlar):
    with open(yol, "w", encoding="utf-8") as f:
        for s in satirlar:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def calistir(etiket, model, quant, satirlar, n=1, sicaklik=0.0, max_token=1200, max_model_len=8192,
             dusunme=False, dusunce_sakla=False, harmony=False, akil="", gpu_bellek=0.90):
    govde = "\n".join(json.dumps(s, ensure_ascii=False) for s in satirlar)
    ek = f"|harmony|{akil}" if harmony or akil else ""   # eski özetler değişmesin (Qwen önbelleği)
    ozet = hashlib.sha256(f"{model}|{quant}|{n}|{sicaklik}|{max_token}|{dusunme}|{dusunce_sakla}{ek}|{govde}"
                          .encode()).hexdigest()[:10]
    girdi, cikti = f"{A2}/{etiket}_{ozet}_girdi.jsonl", f"{A2}/{etiket}_{ozet}.jsonl"
    if not os.path.exists(cikti):
        jsonl_yaz(girdi, satirlar)
        arg = [sys.executable, ISCI, "--model", model, "--girdi", girdi, "--cikti", cikti, "--n", str(n),
               "--sicaklik", str(sicaklik), "--max-token", str(max_token), "--max-model-len", str(max_model_len)]
        if quant:
            arg += ["--quant", quant]
        if dusunme:
            arg.append("--dusunme")
        if dusunce_sakla:
            arg.append("--dusunce-sakla")
        if harmony:
            arg.append("--harmony")
        if akil:
            arg += ["--akil-duzeyi", akil]
        if gpu_bellek != 0.90:
            arg += ["--gpu-bellek", str(gpu_bellek)]
        komut = " ".join(shlex.quote(a) for a in arg)
        print(f"\n>>> {etiket}: {model} ({len(satirlar)} istem × {n})")
        try:
            get_ipython().system(komut)
        except NameError:
            subprocess.run(arg, check=True)
        if not os.path.exists(cikti):
            raise SystemExit(f"{model} çalışmadı ({etiket}). Yukarıdaki hata çıktısını bana yapıştırın.")
    with open(cikti, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}

# %%
# Hücre 6: Çerçeve hakemi varyantları (Qwen3-32B ve gpt-oss-120b, düşünme açık, örneklemeli)
def model_ayari(v):
    return {k: v[k] for k in ("n", "sicaklik", "max_token", "max_model_len", "dusunme", "harmony", "akil",
                              "gpu_bellek") if k in v}


# gpt-oss denemesi: 4 çift, 1 örneklem. KARAR okunamıyorsa tam çalıştırmaya geçmeden dur.
_ilk = next(v for v in VARYANTLAR.values() if v.get("harmony"))
_deneme = [{"id": c.cid, "mesajlar": [{"role": "user", "content": _ilk["istem"].format(a=c.original, b=c.simplified)}]}
           for c in ciftler.head(4).itertuples()]
_s = calistir("deneme_gptoss", _ilk["model"], _ilk["quant"], _deneme, dusunce_sakla=True,
              **{**model_ayari(_ilk), "n": 1})
_KARAR_VAR = re.compile(r"KARAR\s*:\s*(EVET|HAYIR)", re.I)
for i, r in _s.items():
    c = r["ciktilar"][0]
    okundu = bool(_KARAR_VAR.search(c))
    print(f"--- {i}: düşünce {len(r['dusunceler'][0])} kr, cevap {len(c)} kr, karar okundu: {okundu}")
    print(c[-300:])
if not any(_KARAR_VAR.search(r["ciktilar"][0]) for r in _s.values()):
    raise SystemExit("gpt-oss cevabında KARAR okunamadı. Yukarıdaki çıktıyı bana yapıştırın.")

for ad, v in VARYANTLAR.items():
    istemler = [{"id": c.cid, "mesajlar": [{"role": "user", "content": v["istem"].format(a=c.original, b=c.simplified)}]}
                for c in ciftler.itertuples()]
    s = calistir(f"cerceve_{ad}", v["model"], v["quant"], istemler, dusunce_sakla=True, **model_ayari(v))
    ciftler[f"{ad}_cevaplar"] = ciftler["cid"].map(lambda i: s[i]["ciktilar"])
    ciftler[f"{ad}_dusunceler"] = ciftler["cid"].map(lambda i: s[i].get("dusunceler", []))
    bos = sum(c == "" for cs in ciftler[f"{ad}_cevaplar"] for c in cs)
    print(f"{ad}: kesilen/boş cevap {bos} / {len(ciftler) * v['n']}")
    for e, k in ESIKLER[ad].items():
        ciftler[f"{ad}|{e}"] = [hakem_karari(cs[0]) if k is None else hakem_oyu(cs, k)
                                for cs in ciftler[f"{ad}_cevaplar"]]

# Liste hakemi: Aşama 1 sonucu olmayan çiftler için (aynı istem, aynı ayar)
liste_a1 = pd.read_csv(f"{A1}/asama1_adaylar.csv", keep_default_na=False)[["original", "simplified", "liste"]]
liste_gel = pd.read_csv(f"{A1}/hakem_gelistirme.csv", keep_default_na=False)[["original", "simplified", "liste"]]
liste_a1 = pd.concat([liste_a1[liste_a1["liste"] != ""], liste_gel.astype({"liste": str})])
liste_a1 = liste_a1.drop_duplicates(["original", "simplified"])
ciftler = ciftler.merge(liste_a1, on=["original", "simplified"], how="left")
eksik = ciftler[ciftler["liste"].isna()]
if len(eksik):
    s = calistir("liste_eksik", GEMMA, "fp8",
                 [{"id": c.cid, "mesajlar": [{"role": "user", "content": HAKEM_ISTEMI.format(a=c.original, b=c.simplified)}]}
                  for c in eksik.itertuples()], max_token=600)
    ciftler.loc[eksik.index, "liste"] = [str(hakem_karari(s[i]["ciktilar"][0])) for i in eksik["cid"]]
ciftler["liste"] = ciftler["liste"].astype(str).eq("True")
print(f"Liste hakemi: {len(eksik)} çift için yeni çalıştı")

# %%
# Hücre 7: Geliştirme seti sonuçları, iki alt kümede:
#   v2+v3 : önceki denetimlerin rastgele örneklemi (S33 bölmesi, etiket hakemliği uygulanmış)
#   a1    : Aşama 1 kör işaretlemesi; HEPSİ v1 zincirinden geçmiş. Buradaki "yakalama" = v1'in kaçırdığı hatalardan
#           yakalanan pay; "haksız ret" = v1'in kabul ettiği doğru çiftlerden reddedilen pay. A1 zinciri burada
#           yalnız yeni kurallarla yakalar.
#   a1 gemma4: a1'in seçilen üreticiye ait kısmı (yalnız zincirler). "kalan" = zincirden geçen çiftlerdeki hata.
# Not: v3'ün hata türleri a1'de kaçan hatalardan çıkarıldı (örnekler değil); a1 sonucu v3 için biraz iyimserdir.
# Tahmini kabul hatası (yalnız v2+v3): (1-yakalama)·p / [(1-yakalama)·p + (1-haksız)·(1-p)], p = alt kümedeki hata oranı.
def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((p + z * z / (2 * n) - m) / (1 + z * z / n), (p + z * z / (2 * n) + m) / (1 + z * z / n))


g = gel.merge(ciftler, on=["original", "simplified"], how="left")
hatali = g["hata"] == "evet"
kural_gecti = g["kural"] == ""
ALT_KUMELER = {"v2+v3": g["kaynak_set"].isin(["v2", "v3"]), "a1": g["kaynak_set"] == "a1",
               "a1 gemma4": (g["kaynak_set"] == "a1") & (g["uretici"] == "gemma4")}


def olc(maske, ad, gecti):
    h_, d_ = hatali & maske, ~hatali & maske
    yak, hak = int((h_ & ~gecti).sum()), int((d_ & ~gecti).sum())
    y, h = yak / max(1, h_.sum()), hak / max(1, d_.sum())
    alt, _ = wilson(yak, int(h_.sum()))
    p = h_.sum() / max(1, maske.sum())
    kabul_hata = (1 - y) * p / max(1e-9, (1 - y) * p + (1 - h) * (1 - p))
    kalan_h, kalan = int((h_ & gecti).sum()), int((maske & gecti).sum())
    return dict(varyant=ad, yakalama=f"{yak}/{int(h_.sum())}", yakalama_pct=round(100 * y),
                yakalama_alt95=round(100 * alt), haksiz_ret=f"{hak}/{int(d_.sum())}", haksiz_ret_pct=round(100 * h),
                kalan=f"{kalan_h}/{kalan}", tahmini_kabul_hatasi_pct=round(100 * kabul_hata, 1))


olcumler = {"A1 çerçeve v1 (sıcaklık 0)": g["cerceve_a1"].eq(True), "liste (Gemma)": g["liste"].eq(True),
            "A1 zincir: kural+v1+liste": kural_gecti & g["cerceve_a1"].eq(True) & g["liste"].eq(True)}
for ad in VARYANTLAR:
    for e in ESIKLER[ad]:
        olcumler[f"zincir: kural+{ad}|{e}+liste"] = kural_gecti & g[f"{ad}|{e}"].eq(True) & g["liste"].eq(True)
for x, y in BIRLESIK:
    olcumler[f"zincir: kural+{x}+{y}+liste"] = kural_gecti & g[x].eq(True) & g[y].eq(True) & g["liste"].eq(True)
tablolar = []
for kume, maske in ALT_KUMELER.items():
    t = pd.DataFrame([olc(maske, ad, gecti) for ad, gecti in olcumler.items()])
    if kume != "v2+v3":
        t = t.drop(columns=["tahmini_kabul_hatasi_pct"])
    if kume == "a1 gemma4":
        t = t[t["varyant"].str.startswith(("zincir", "A1 zincir"))].drop(columns=["haksiz_ret", "haksiz_ret_pct"])
    print(f"\n=== {kume}: {int((hatali & maske).sum())} hatalı / {int((~hatali & maske).sum())} doğru")
    print(t.to_string(index=False))
    tablolar.append(t.assign(alt_kume=kume))
tablo = pd.concat(tablolar)
g.to_csv(f"{A2}/hakem_ayar_gelistirme.csv", index=False)
tablo.to_csv(f"{A2}/hakem_ayar_tablo.csv", index=False)

# %%
# Hücre 8: v2 incelemesi: zincirin kaçırdığı hatalar ve v2'nin haksız retleri (gerekçe = FARKLAR bölümü)
SECIM = "g3|hayir>=1"   # tabloya göre değiştirin


def farklar(cevap):
    m = re.search(r"FARKLAR\W*(.*?)(?:KARAR|\Z)", cevap or "", re.S | re.I)
    return re.sub(r"\s+", " ", (m.group(1) if m else cevap or "")).strip()[:500]


ad = SECIM.split("|")[0]
zincir = kural_gecti & g[SECIM] & g["liste"].eq(True)
print(f"=== {SECIM}: zincirin kaçırdığı hatalar")
for _, r in g[hatali & zincir].iterrows():
    uretici = f" {r['uretici']}" if r.get("uretici") else ""
    print(f"- [{r['kaynak_set']} {r['kaynak_id']}{uretici}] {r['kanun']} md.{r['madde']}: {r['not']}")
print(f"\n=== {SECIM}: doğru etiketli ama reddedilen çiftler (ilk 25)")
for _, r in g[~hatali & ~g[SECIM]].head(25).iterrows():
    hayirlar = [farklar(c) for c in r[f"{ad}_cevaplar"] if not hakem_karari(c)]
    print(f"- [{r['kaynak_set']} {r['kaynak_id']}] B: {r['simplified'][:160]}")
    print(f"    gerekçe: {hayirlar[0] if hayirlar else '-'}")

# %%
# Hücre 9: Aşama 1 adaylarında verim (kaynak başına en az bir kabul edilen aday)
if ADAYLARDA_OLC:
    ad_ = (aday[aday["uretici"].isin(ADAY_URETICILERI)].drop(columns=["cerceve", "liste"])
           .merge(ciftler, on=["original", "simplified"], how="left"))
    gecen = ad_["kural"] == ""
    sonuc = {"A1 zinciri (v1, sıcaklık 0)": gecen & ad_["iki_hakem"].astype(str).eq("True")}
    for ad in VARYANTLAR:
        for e in ESIKLER[ad]:
            sonuc[f"{ad}|{e}"] = gecen & ad_[f"{ad}|{e}"].eq(True) & ad_["liste"].eq(True)
    for x, y in BIRLESIK:
        sonuc[f"{x}+{y}"] = gecen & ad_[x].eq(True) & ad_[y].eq(True) & ad_["liste"].eq(True)
    v = pd.DataFrame({k: ad_.assign(k=s).groupby("uretici")
                     .apply(lambda x: round(100 * x[x["k"]]["kaynak_id"].nunique() / x["kaynak_id"].nunique(), 1),
                            include_groups=False)
                      for k, s in sonuc.items()}).T
    print("Kaynak kabul oranı (%), zincir = güncel kurallar + çerçeve + liste:")
    print(v.to_string())
    keep = ["uretici", "kaynak_id", "aday", "original", "simplified", "kural", "iki_hakem", "liste"] + \
           [f"{a}|{e}" for a in VARYANTLAR for e in ESIKLER[a]] + [f"{a}_cevaplar" for a in VARYANTLAR]
    ad_[keep].to_csv(f"{A2}/hakem_ayar_adaylar.csv", index=False)
print("\nHücre 7 tablosunu, Hücre 8 çıktısını ve Hücre 9 tablosunu bana yapıştırın.")

# %%
# Hücre 10: Dış üretim çiftlerine hakemler (spec S38). Çiftler scripts/harici_uretim.py ile üretildi ve kurallardan
# geçti; burada yalnız oylar toplanır, zincir seçimi geliştirme sonuçlarına (Hücre 7) göre yerelde yapılır.
# Parçalar ayrı ayrı önbelleğe yazılır: oturum koparsa Hücre 3-5'i ve bu hücreyi yeniden çalıştırın, biten parçalar
# atlanır. Sıra model başına (her parça modeli yeniden yükler).
HARICI = f"{D}/harici/harici_v2.csv"
# Geliştirme sonucu (spec S38, Gemini sonucu): çerçeve hakemi Gemini v2 (ayrı defter, colab_gemini_hakem).
# gpt-oss/Qwen3 aynı satırlarda Gemini'den hem az yakalıyor hem çok haksız ret veriyor; birleşim de değer katmıyor.
# Bu yüzden burada varsayılan yalnız Gemma liste hakemi. Gemini erişimi hiç olmazsa yedek için ["v3"] ekleyin.
HARICI_VARYANTLAR = []
PARCA = 1000
if os.path.exists(HARICI):
    h = pd.read_csv(HARICI, keep_default_na=False)
    h["hid"] = [f"h{i:05d}" for i in range(len(h))]
    print(f"Dış üretim çifti: {len(h)}")

    def parcali(etiket, model, quant, istem_kur, **ayar):
        cev = {}
        for bas in range(0, len(h), PARCA):
            p = h.iloc[bas:bas + PARCA]
            s = calistir(f"{etiket}_{bas:05d}", model, quant,
                         [{"id": r.hid, "mesajlar": [{"role": "user", "content": istem_kur(r)}]} for r in p.itertuples()],
                         **ayar)
            cev.update({i: x["ciktilar"] for i, x in s.items()})
        return h["hid"].map(cev)

    hs = h[["kaynak_id", "kanun", "madde", "original", "simplified"]].copy()
    for ad in HARICI_VARYANTLAR:
        v = VARYANTLAR[ad]
        hs[f"{ad}_cevaplar"] = parcali(f"harici_{ad}", v["model"], v["quant"],
                                       lambda r, v=v: v["istem"].format(a=r.original, b=r.simplified), **model_ayari(v))
        hs[f"{ad}_hayir"] = hs[f"{ad}_cevaplar"].map(lambda cs: sum(not hakem_karari(c) for c in cs))
        print(f"{ad}: boş cevap {sum(c == '' for cs in hs[f'{ad}_cevaplar'] for c in cs)}; "
              f"HAYIR sayısı dağılımı {hs[f'{ad}_hayir'].value_counts().sort_index().to_dict()}")
    hs["liste_cevap"] = parcali("harici_liste", GEMMA, "fp8", lambda r: HAKEM_ISTEMI.format(a=r.original, b=r.simplified),
                                max_token=600).map(lambda cs: cs[0])
    hs["liste"] = hs["liste_cevap"].map(hakem_karari)
    print(f"liste: kabul {int(hs['liste'].sum())} / {len(hs)}")
    hs.to_csv(f"{A2}/harici_hakem.csv", index=False)
    print(f"Yazıldı: {A2}/harici_hakem.csv  -> bunu data/processed/harici/ altına indirin.")
else:
    print(f"{HARICI} yok; dış üretim hakemi atlandı.")
