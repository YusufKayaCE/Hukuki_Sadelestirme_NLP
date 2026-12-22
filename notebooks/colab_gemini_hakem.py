# %% [markdown]
# # Aşama 2: Gemini 3.1 Pro çerçeve hakemi (GEMINI_API_KEY sırrı ya da google.colab.ai, GPU'suz)
#
# **Neden:** Qwen3-32B çerçeve hakemi istemle aşılamayan bir tavanda (spec S37): rol tersine dönmesi, "ancak"
# kapsamı, düşen sınırlayıcı nitelemeler hiçbir ayarda yakalanmıyor. Colab Pro+ `google.colab.ai` ile API anahtarı
# olmadan sınır (frontier) modele erişim var. Bu defter Gemini'yi aynı v2/v3 istemleriyle **geliştirme setinde**
# ölçer; sonuç iyiyse dış üretim çiftlerini (harici_v2) de oylar.
#
# **Çalışma zamanı:** GPU GEREKMEZ (CPU oturumu yeter); A100 defteriyle aynı anda çalışabilir.
# **Önbellek:** Her cevap Drive'a anında yazılır (`asama2/gemini_onbellek.jsonl`); kopan oturum kaldığı yerden sürer.
# **Hazırlık:** Drive'da güncel `sade_ornekler.py`, `sade_filtreler.py`, `hakem_etiketli.csv` (`4936017f6d1a`)
# ve dış üretim için `harici/harici_v2.csv`.
# **Bilinmeyen:** kota, hız sınırı, sıcaklık/örneklem ayarı. Hücre 2 bunları küçük bir denemeyle gösterir.

# %%
# Hücre 1: Ayarlar ve modeller
import os, sys, re, json, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from google.colab import drive, ai

drive.mount("/content/drive")
D = "/content/drive/MyDrive/hukuki_sadelestirme"
A2 = f"{D}/asama2"
os.makedirs(A2, exist_ok=True)
sys.path.insert(0, D)
import sade_ornekler
from sade_filtreler import kontrol
from sade_ornekler import hakem_karari
if not hasattr(sade_ornekler, "CERCEVE_HAKEM_ISTEMI_V3"):
    raise SystemExit("Drive'daki sade_ornekler.py eski. Güncel dosyayı yükleyin.")

MODELLER = ai.list_models()
print("Modeller:", MODELLER)
MODEL = "google/gemini-3.1-pro-preview"  # listedeki en güçlü (pro) model
if MODEL not in MODELLER:
    raise SystemExit(f"{MODEL} listede yok. Listedeki en güçlü pro modeli MODEL'e yazın: {MODELLER}")
# v3, Qwen'de v2'den iyi çıkmadı ve daha uzun; kota sınırlı olduğu için yalnız v2 (spec S37, S38).
ISTEMLER = {"v2": sade_ornekler.CERCEVE_HAKEM_ISTEMI_V2}
# Çıktı tavanı (düşünce + cevap). Vekil sunucu her çağrının en kötü maliyetini bu tavana göre kotadan ayırır;
# tavan verilmezse çağrı başına ~0,79 $ ayrılır ve kota hızla biter. Kesilen cevap önbelleğe yazılmaz.
MAX_TOKEN = 8192
ORNEKLEM = 1                             # çift başına bağımsız çağrı; deneme sonucuna göre artırılabilir
ISCI = 4                                 # eşzamanlı çağrı; hız sınırı hatası çoksa düşürün
HARICI_DE = False                        # geliştirme sonucu iyiyse True yapıp Hücre 5'i çalıştırın
ONBELLEK = f"{A2}/gemini_onbellek.jsonl"

# %%
# Hücre 2: Çağrı, yeniden deneme ve önbellek + 3 çiftlik deneme
_kilit = threading.Lock()
onbellek = {}
if os.path.exists(ONBELLEK):
    with open(ONBELLEK, encoding="utf-8") as f:
        for s in f:
            if s.strip():
                r = json.loads(s)
                onbellek[r["anahtar"]] = r["cevap"]
print(f"Önbellekte {len(onbellek)} cevap")


def anahtar(istem_adi, ornek, a, b):
    return hashlib.sha1(f"{MODEL}|{istem_adi}|{ornek}|{a}|{b}".encode()).hexdigest()


# İki yol:
# 1) Colab sırlarında GEMINI_API_KEY varsa doğrudan Gemini API (ücretli, kota sorunu yok). colab.ai kotası
#    ~560 çağrıdan sonra bitti ve 11 saatte yalnız 2 çağrılık yenilendi; 3.450 dış çift için yetmez.
# 2) Yoksa google.colab.ai vekili. generate_text max_tokens geçirmez; aynı istemciyi (kütüphanenin kendi
#    belirteci ve adresiyle) doğrudan kurup tavanı veriyoruz.
# Önbellek anahtarı iki yolda da MODEL ("google/..."); aynı model olduğu için eski cevaplar korunur.
from openai import OpenAI
try:
    from google.colab import userdata
    _api_anahtari = userdata.get("GEMINI_API_KEY")
except Exception:
    _api_anahtari = None
API_YOLU = bool(_api_anahtari)
if API_YOLU:
    _istemci = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=_api_anahtari)
    CAGRI_MODELI = MODEL.removeprefix("google/")
    ISCI = max(ISCI, 8)   # ücretli API hız sınırı daha geniş
    print(f"Doğrudan Gemini API: {CAGRI_MODELI}, {ISCI} eşzamanlı")
else:
    _istemci = OpenAI(base_url=f"{ai._get_model_proxy_host()}/models/openapi", api_key=ai._get_model_proxy_token())
    CAGRI_MODELI = MODEL
    print(f"google.colab.ai vekili: {CAGRI_MODELI}")
KULLANIM = []                            # her başarılı çağrının token kullanımı (Hücre 4 özetler)
KOTA_BITTI = threading.Event()           # kota hatası görülünce kalan çağrılar hiç gönderilmez
KESILEN = {}                             # bu oturumda kesilen çiftler; döngüde tekrar tekrar ödenmesin


def cagir(metin, deneme=6):
    if KOTA_BITTI.is_set():
        return "HATA: kota bitti (çağrı gönderilmedi)"
    bekle = 5
    for i in range(deneme):
        try:
            r = _istemci.chat.completions.create(model=CAGRI_MODELI, messages=[{"role": "user", "content": metin}],
                                                 max_tokens=MAX_TOKEN)
            c = r.choices[0]
            if r.usage:
                KULLANIM.append(r.usage.model_dump())
            if c.finish_reason == "length":
                return f"HATA: kesildi (MAX_TOKEN={MAX_TOKEN})"
            return c.message.content or ""
        except Exception as e:   # hız sınırı / geçici hata
            metin_e = f"{type(e).__name__} {e}"
            if "quota" in metin_e.lower() and not API_YOLU:   # API'de 429 hız sınırıdır: bekleyip yeniden dene
                KOTA_BITTI.set()
            kalici = any(x in metin_e for x in ("NotFound", "404", "400", "PermissionDenied", "403"))
            if kalici or i == deneme - 1:   # kalıcı hatada beklemeden dön
                return f"HATA: {type(e).__name__}: {str(e)[:300]}"
            time.sleep(bekle)
            bekle = min(bekle * 2, 120)


def hakemle(istem_adi, a, b, ornek):
    k = anahtar(istem_adi, ornek, a, b)
    if k in onbellek:
        return onbellek[k]
    if k in KESILEN:
        return KESILEN[k]
    cevap = cagir(ISTEMLER[istem_adi].format(a=a, b=b))
    if cevap.startswith("HATA: kesildi"):
        KESILEN[k] = cevap
    if not cevap.startswith("HATA:"):
        with _kilit:
            onbellek[k] = cevap
            with open(ONBELLEK, "a", encoding="utf-8") as f:
                f.write(json.dumps({"anahtar": k, "cevap": cevap}, ensure_ascii=False) + "\n")
    return cevap


def toplu(ciftler, istem_adi, etiket, sessiz=False):
    """ciftler: original, simplified sütunlu DataFrame -> her satır için ORNEKLEM cevaplık liste."""
    isler = [(i, o, s, j) for i, (o, s) in enumerate(zip(ciftler["original"], ciftler["simplified"]))
             for j in range(ORNEKLEM)]
    sonuc = [[None] * ORNEKLEM for _ in range(len(ciftler))]
    t0, biten, hata = time.time(), 0, 0
    with ThreadPoolExecutor(ISCI) as ex:
        fut = {ex.submit(hakemle, istem_adi, o, s, j): (i, j) for i, o, s, j in isler}
        for f in as_completed(fut):
            i, j = fut[f]
            sonuc[i][j] = f.result()
            biten += 1
            hata += sonuc[i][j].startswith("HATA:")
            if biten == len(isler) or (not sessiz and biten % 50 == 0):
                print(f"  {etiket} {istem_adi}: {biten}/{len(isler)}, hata {hata}, {time.time() - t0:.0f} sn")
    return sonuc


etiketli = pd.read_csv(f"{D}/hakem_etiketli.csv", keep_default_na=False)
gel = etiketli[etiketli["bolum"] == "gelistirme"].reset_index(drop=True)   # ayrılmış bölüm KULLANILMAZ
gel["kural"] = [kontrol(o, s) for o, s in zip(gel["original"], gel["simplified"])]
gel = gel[gel["kural"] == ""].reset_index(drop=True)   # zincirde kuraldan kalan çift hakeme gitmez
# a1 (dürüst test: v2 istem örnekleri v2/v3 kümesinden geldi) önce; kota biterse en değerli kısım ölçülmüş olur
gel = gel.sort_values("kaynak_set", key=lambda k: k.ne("a1"), kind="stable").reset_index(drop=True)
t0 = time.time()
deneme = toplu(gel.head(3), "v2", "deneme")
print(f"3 çift: {time.time() - t0:.0f} sn")
for c in deneme:
    print("----\n", c[0][-600:], "\nkarar okundu:", bool(re.search(r"KARAR\s*:\s*(EVET|HAYIR)", c[0], re.I)))

# %%
# Hücre 3: Geliştirme setinde v2 ve v3 (kurallardan geçen çiftler; ayrılmış bölüm yok)
print(f"Geliştirme, kurallardan geçen: {len(gel)} çift; {len(ISTEMLER)} istem × {ORNEKLEM} örneklem")
for ad in ISTEMLER:
    gel[f"gm_{ad}_cevaplar"] = toplu(gel, ad, "geliştirme")
    gel[f"gm_{ad}_hayir"] = gel[f"gm_{ad}_cevaplar"].map(lambda cs: sum(not hakem_karari(c) for c in cs))
    gel[f"gm_{ad}_hata"] = gel[f"gm_{ad}_cevaplar"].map(lambda cs: sum(c.startswith("HATA:") for c in cs))
gel.to_csv(f"{A2}/gemini_gelistirme.csv", index=False)
print(f"Yazıldı: {A2}/gemini_gelistirme.csv")

# %%
# Hücre 4: Kaba özet (yalnız Gemini çerçevesi; liste ve diğer hakemlerle birleşimi yerelde hesaplanır)
hatali = gel["hata"] == "evet"
satir = []
for kume, m in {"v2+v3": gel["kaynak_set"].isin(["v2", "v3"]), "a1": gel["kaynak_set"] == "a1",
                "a1 gemma4": (gel["kaynak_set"] == "a1") & (gel["uretici"] == "gemma4")}.items():
    for ad in ISTEMLER:
        olculen = m & gel[f"gm_{ad}_hata"].eq(0)   # HATA'lı satır ölçüme girmez (yoksa ret sayılırdı)
        for e in range(1, ORNEKLEM + 1):
            ret = gel[f"gm_{ad}_hayir"] >= e
            satir.append(dict(alt_kume=kume, varyant=f"gemini {ad}|hayir>={e}",
                              yakalama=f"{int((ret & hatali & olculen).sum())}/{int((hatali & olculen).sum())}",
                              haksiz_ret=f"{int((ret & ~hatali & olculen).sum())}/{int((~hatali & olculen).sum())}",
                              kalan=f"{int((~ret & hatali & olculen).sum())}/{int((~ret & olculen).sum())}",
                              olculmeyen=int((m & ~olculen).sum())))
print(pd.DataFrame(satir).to_string(index=False))
if KULLANIM:
    k = pd.DataFrame(KULLANIM)
    print(f"\nBu oturumda {len(k)} çağrı; ortalama token: girdi {k['prompt_tokens'].mean():.0f}, "
          f"çıktı {k['completion_tokens'].mean():.0f}, en çok çıktı {k['completion_tokens'].max()}")
if KOTA_BITTI.is_set():
    print("UYARI: kota bitti; HATA'lı satırlar ölçülmedi. Kota yenilenince Hücre 1-4'ü yeniden çalıştırın.")
print("\nBu tabloyu bana yapıştırın; gemini_gelistirme.csv'yi data/processed/asama2/ altına indirin.")

# %%
# Hücre 5: Dış üretim çiftleri (HARICI_DE = True ise)
HARICI = f"{D}/harici/harici_v2.csv"
if HARICI_DE and os.path.exists(HARICI):
    h = pd.read_csv(HARICI, keep_default_na=False)
    for ad in ISTEMLER:
        h[f"gm_{ad}_cevaplar"] = toplu(h, ad, "harici")
        h[f"gm_{ad}_hayir"] = h[f"gm_{ad}_cevaplar"].map(lambda cs: sum(not hakem_karari(c) for c in cs))
        h[f"gm_{ad}_hata"] = h[f"gm_{ad}_cevaplar"].map(lambda cs: sum(c.startswith("HATA:") for c in cs))
        print(f"{ad}: HATA'lı (ölçülmeyen) çift {int(h[f'gm_{ad}_hata'].gt(0).sum())}")
    h.to_csv(f"{A2}/gemini_harici.csv", index=False)
    print(f"Yazıldı: {A2}/gemini_harici.csv  -> data/processed/harici/ altına indirin.")
else:
    print("Dış üretim atlandı (HARICI_DE = False ya da dosya yok).")

# %%
# Hücre 6: Kota bekleyen döngü. Geliştirmedeki eksikleri ve dış üretim çiftlerini (harici_v2) tamamlar.
# Kota bitince BEKLE_DK dakika bekleyip yeniden dener; önbellekteki cevaplar yeniden sorulmaz. Her turda
# gemini_gelistirme.csv, gemini_harici.csv ve ilerleme için gemini_durum.json Drive'a yazılır.
# Pro+ arka planda çalıştırma: sekme kapansa da sürer (oturum üst sınırı ~24 saat).
BEKLE_DK, SURE_SAAT = 30, 23
DURUM = f"{A2}/gemini_durum.json"
hx = pd.read_csv(f"{D}/harici/harici_v2.csv", keep_default_na=False)


def tamamla(df, ad_dosya, etiket):
    for ad in ISTEMLER:
        df[f"gm_{ad}_cevaplar"] = toplu(df, ad, etiket, sessiz=True)
        df[f"gm_{ad}_hayir"] = df[f"gm_{ad}_cevaplar"].map(lambda cs: sum(not hakem_karari(c) for c in cs))
        df[f"gm_{ad}_hata"] = df[f"gm_{ad}_cevaplar"].map(lambda cs: sum(c.startswith("HATA:") for c in cs))
    df.to_csv(f"{A2}/{ad_dosya}", index=False)
    cev = [c for ad in ISTEMLER for cs in df[f"gm_{ad}_cevaplar"] for c in cs]
    return sum(c.startswith("HATA:") and not c.startswith("HATA: kesildi") for c in cev), \
        sum(c.startswith("HATA: kesildi") for c in cev)


bas = time.time()
while True:
    KOTA_BITTI.clear()
    eg, kg = tamamla(gel, "gemini_gelistirme.csv", "geliştirme")
    eh, kh = tamamla(hx, "gemini_harici.csv", "harici")
    d = dict(zaman=time.strftime("%Y-%m-%d %H:%M:%S"), eksik_gelistirme=eg, eksik_harici=eh,
             kesilen=kg + kh, kota_bitti=KOTA_BITTI.is_set(), harici_toplam=len(hx), onbellek=len(onbellek))
    json.dump(d, open(DURUM, "w"), ensure_ascii=False)
    print(d)
    if eg == 0 and eh == 0:
        print("Tamamlandı.")
        break
    if time.time() - bas > SURE_SAAT * 3600:
        print("Süre doldu; oturumu yenileyip Hücre 1, 2 ve 6'yı yeniden çalıştırın.")
        break
    time.sleep(BEKLE_DK * 60)

