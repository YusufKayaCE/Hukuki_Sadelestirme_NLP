"""Dış ajanla (Antigravity / Gemini) çerçeve hakemliği: v2 istemi, 30'luk partiler, anında kayıt.

Akış (spec S38):
  1. Kalibrasyon: geliştirme setinin a1 çiftleri (kurallardan geçen 287 çift). Önce Gemini API'nin oylayamadığı
     39 çift, sonra API'nin oyladığı 248 çift körleme. Etiketler partide yer almaz.
  2. Kalibrasyon bitince betik durur; kullanıcı `rapor` ile sonucu görür, uygunsa `onayla` çalıştırır.
  3. Dış üretim: data/processed/harici/harici_v2.csv (3.450 çift), kimlik h00000... (colab_hakem_ayar Hücre 10 ile aynı).

Komutlar:
  python scripts/dis_hakem_kaydet.py sonraki   # sıradaki partiyi dis_hakem_parti.md'ye yazar ve ekrana basar
  python scripts/dis_hakem_kaydet.py kaydet    # dis_hakem_cevap.md'yi doğrular, harici_gemini_v2.csv'ye ekler
  python scripts/dis_hakem_kaydet.py durum
  python scripts/dis_hakem_kaydet.py rapor     # yalnız kullanıcı: a1 etiketleriyle karşılaştırma
  python scripts/dis_hakem_kaydet.py onayla    # yalnız kullanıcı: dış üretim partilerini açar
  Hepsi `--gecis N` alır: bağımsız N. tur (ayrı dosyalar, 10'luk parti, karışık sıra, yeni kimlikler).

Ajanın her çifti kendisinin değerlendirmesi için doğrulama:
  - Cevap v2 yönteminin bölümlerini içermeli (ÇERÇEVE A, ÇERÇEVE B, FARKLAR) ve son satırı KARAR olmalı.
  - ÇERÇEVE A bölümü A'nın, ÇERÇEVE B bölümü B'nin sözcüklerini anmalı (şablon cevap geçmez).
  - KARAR rubrikle tutarlı olmalı: HAYIR ise FARKLAR'da en az bir "SONUÇ:" satırı, EVET ise hiç yok.
  - Aynı cevap iki çiftte tekrar edemez; parti kodu eşleşmeli; parti verildikten sonra en az EN_AZ_SURE_SN geçmeli.
"""
import argparse
import csv
import difflib
import json
import os
import re
import secrets
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sade_filtreler import kucuk  # noqa: E402
from sade_ornekler import CERCEVE_HAKEM_ISTEMI_V2, _KARAR, hakem_karari  # noqa: E402

KOK = Path(__file__).resolve().parent.parent
PARTI_BOYU = 30
SONRAKI_BOYU = 10           # 2. ve sonraki geçişler: küçük parti, daha dikkatli okuma (1. geçiş çift başına ~3 sn sürdü)
EN_AZ_SURE_SN = 60          # 30 çifti rubrikle yazmak bundan uzun sürer; anlık cevap betikle üretilmiş demektir
KOPYA_ESIGI = 0.85         # başka geçişteki cevaba bu benzerlikten yakınsa bağımsız değerlendirme sayılmaz
YENI_HAKEM_GECISI = 4       # geçiş 1-3 Antigravity/Gemini; 4+ başka model (GPT): kendi kalibrasyonu, eksik çiftler önce
# Kotalar bitince (spec S38, 2026-12-12): Gemini geçiş 3 yalnız başka geçişin oylamadığı çiftleri sondan başa alır,
# GPT geçiş 4 baştan ileri gider; ortada buluşurlar. Geçiş 3 oysuz çift kalmayınca durur.
GERIYE_OYSUZ_GECISLER = {3}
# Geçiş 5 (Claude): kalibrasyonu zayıf (kalan 5/256), yalnız yedek oy (spec S38). Açık partisi hiçbir geçişte,
# oyları G3'ün sırasında "oylandı" sayılmaz. G4 (GPT) kayıtlı G5 oylarını sayar: G5'in kaldığı yerden devam eder,
# G5'li çiftlere en sonda döner (kullanıcı kararı 2026-12-13). Aynı gün ikinci karar: G4 G5'li çiftlere hiç dönmez,
# oysuzlar bitince durur (OYSUZDA_DURAN_GECISLER).
YEDEK_GECISLER = {5}
# Oysuz çift kalmayınca duran geçişler. G4 (GPT) 2026-12-13 kullanıcı kararıyla eklendi: başka geçişin (G5 dahil)
# oyladığı çifti yeniden oylamaz, oysuzları bitirince BİTTİ der.
OYSUZDA_DURAN_GECISLER = GERIYE_OYSUZ_GECISLER | {4}
SUTUNLAR = ["kume", "id", "kaynak_set", "kaynak_id", "kanun", "madde", "uretici", "karar", "gerekce", "cevap",
            "parti", "sure_sn", "zaman"]

# v2 istemi birebir: A/B yuvasından önceki ve sonraki kısım
_YUVA = "A: {a}\nB: {b}"
assert CERCEVE_HAKEM_ISTEMI_V2.count(_YUVA) == 1
ISTEM_BAS, ISTEM_SON = (p.strip() for p in CERCEVE_HAKEM_ISTEMI_V2.split(_YUVA))


def yollar(kok=KOK, gecis=1):
    """gecis: bağımsız değerlendirme turu. Her geçişin kendi kayıt, parti ve onay dosyası var."""
    p = Path(kok) / "data" / "processed"
    h = p / "harici"
    e = "" if gecis == 1 else f"_gecis{gecis}"
    return dict(gecis=gecis, kok=Path(kok),
                gelistirme=p / "asama2" / "gemini_gelistirme.csv", liste=p / "asama2" / "hakem_ayar_gelistirme.csv",
                harici=h / "harici_v2.csv", cikti=h / f"harici_gemini_v2{e}.csv", parti_md=h / f"dis_hakem_parti{e}.md",
                parti_json=h / f"dis_hakem_parti{e}.json", cevap=h / f"dis_hakem_cevap{e}.md",
                onay=h / f"dis_hakem_onay{e}.txt")


def kuyruk(y):
    """Tüm iş sırası: kalibrasyon (a1; önce API'de eksik olanlar) sonra dış üretim. Etiket sütunu taşımaz."""
    g = pd.read_csv(y["gelistirme"], keep_default_na=False)
    g = g[g["kaynak_set"] == "a1"].copy()
    if y["gecis"] == 1:
        g["_sira"] = g["gm_v2_hata"].ne(1)      # eksikler (hata=1) önce, sonra ölçülmüşler; kendi içinde sıra korunur
        g = g.sort_values("_sira", kind="stable")
    else:                                       # sonraki geçişler: başka sıra, başka kimlik (önceki turla eşleşmesin)
        g = g.sample(frac=1, random_state=y["gecis"])
    g["id"] = [f"k{i:04d}" for i in range(len(g))]   # nötr kimlik: üretici modeli ajana sızmasın
    g["kume"] = "kalibrasyon"
    h = pd.read_csv(y["harici"], keep_default_na=False)
    h["id"] = [f"h{i:05d}" for i in range(len(h))]
    h["uretici"] = ""
    h["kume"] = "harici"
    h["_oy"] = 0
    if y["gecis"] >= YENI_HAKEM_GECISI or y["gecis"] in GERIYE_OYSUZ_GECISLER:
        h["_oy"] = h["id"].map(_baska_gecis_oylari(y)).fillna(0).astype(int)
    if y["gecis"] >= YENI_HAKEM_GECISI:          # başka modelin geçişi: önceki geçişlerin hiç oylamadığı çiftler önce
        h = h.sort_values("_oy", kind="stable")
    elif y["gecis"] in GERIYE_OYSUZ_GECISLER:    # oysuzlar sondan başa; oylular sonda (sonraki() orada durdurur)
        h = h.iloc[::-1].sort_values("_oy", kind="stable")
    g["_oy"] = 0
    s = ["kume", "id", "kaynak_set", "kaynak_id", "kanun", "madde", "uretici", "original", "simplified", "_oy"]
    k = pd.concat([g[s], h[s]], ignore_index=True)
    assert not k["id"].duplicated().any()
    return k


def _baska_gecis_oylari(y):
    """Dış üretim kimliği başına diğer geçişlerdeki oy sayısı; açık (verilmiş, kaydedilmemiş) partiler de sayılır.
    Yedek geçişlerin oyları yalnız yedek geçişin kendi sırasında ve GPT geçişinde (kayıtlı oylar; açık parti değil)
    sayılır: kullanıcı kararı 2026-12-13, GPT G5'in kaldığı yerden devam eder (spec S38)."""
    def sayilir(f, kendi, kayit):
        m = re.search(r"_gecis(\d+)$", f.stem)
        yedek = int(m.group(1) if m else 1) in YEDEK_GECISLER
        gpt = y["gecis"] >= YENI_HAKEM_GECISI and y["gecis"] not in YEDEK_GECISLER
        return f != kendi and (y["gecis"] in YEDEK_GECISLER or not yedek or (gpt and kayit))
    say = {}
    for f in y["cikti"].parent.glob("harici_gemini_v2*.csv"):
        if sayilir(f, y["cikti"], True):
            for i in pd.read_csv(f, keep_default_na=False, dtype=str, usecols=["id"])["id"]:
                say[i] = say.get(i, 0) + 1
    for f in y["cikti"].parent.glob("dis_hakem_parti*.json"):
        if sayilir(f, y["parti_json"], False):
            for i in json.loads(f.read_text(encoding="utf-8"))["ids"]:
                say[i] = say.get(i, 0) + 1
    return pd.Series(say, dtype=int)


def kayitli(y):
    if not y["cikti"].exists():
        return pd.DataFrame(columns=SUTUNLAR)
    return pd.read_csv(y["cikti"], keep_default_na=False, dtype=str)


def parti_metni(p, no, kod, cevap_yolu):
    parcalar = [f"PARTİ: {no}  KOD: {kod}  ÇİFT: {len(p)}", "",
                "Her çift için aşağıdaki hakem istemini (yöntem birebir) ayrı ayrı uygula.", "",
                "=== HAKEM İSTEMİ (A/B yerine aşağıdaki çiftleri koy) ===", ISTEM_BAS, "", "A: <çiftin A'sı>",
                "B: <çiftin B'si>", "", ISTEM_SON, "=== İSTEM SONU ===", ""]
    for r in p.itertuples():
        parcalar += [f"### ÇİFT {r.id}", f"A: {r.original}", f"B: {r.simplified}", ""]
    parcalar += ["=== CEVAP BİÇİMİ ===",
                 f"{cevap_yolu} dosyasını şöyle yaz:",
                 f"İlk satır: KOD: {kod}",
                 "Sonra her çift için sırayla:",
                 "### ÇİFT <id>",
                 "ÇERÇEVE A: ... (8 alan, A'nın kendi sözcükleriyle)",
                 "ÇERÇEVE B: ... (8 alan, yalnız B'ye göre)",
                 "FARKLAR: ... (her fark için SONUÇ: satırı) ya da FARKLAR: yok",
                 "KARAR: EVET  ya da  KARAR: HAYIR   (çiftin son satırı)"]
    return "\n".join(parcalar) + "\n"


def sonraki(y=None):
    y = y or yollar()
    if y["parti_json"].exists() and y["gecis"] in GERIYE_OYSUZ_GECISLER and not y["cevap"].exists():
        ids = json.loads(y["parti_json"].read_text(encoding="utf-8"))["ids"]
        if _baska_gecis_oylari(y).reindex(ids).fillna(0).gt(0).any():   # bu arada başka geçiş oyladı: partiyi bırak
            y["parti_json"].unlink()
            print("(Önceki açık partinin çiftleri başka geçişte oylandı; yeni parti veriliyor.)")
    if y["parti_json"].exists():                                  # yarım parti: aynısını yeniden ver
        print(y["parti_md"].read_text(encoding="utf-8"))
        print(f"(Bu parti henüz kaydedilmedi. Cevabı {y['cevap']} dosyasına yazıp `kaydet` çalıştır.)")
        return "yarim"
    k = kuyruk(y)
    kalan = k[~k["id"].isin(set(kayitli(y)["id"]))]
    if kalan.empty:
        print("BİTTİ: tüm çiftler kaydedildi.")
        return "bitti"
    if kalan["kume"].iloc[0] == "harici" and not y["onay"].exists():
        print("KALİBRASYON TAMAM. DUR: kullanıcı `rapor` ile sonucu inceleyip `onayla` çalıştırmadan devam etme.")
        return "onay_bekliyor"
    if y["gecis"] in OYSUZDA_DURAN_GECISLER and kalan["kume"].iloc[0] == "harici" and kalan["_oy"].iloc[0] > 0:
        print("BİTTİ: başka geçişte oylanmamış çift kalmadı.")
        return "bitti"
    boy = PARTI_BOYU if y["gecis"] == 1 else SONRAKI_BOYU
    p = kalan[kalan["kume"] == kalan["kume"].iloc[0]].head(boy)   # bir parti tek kümeden
    no = int(kayitli(y)["parti"].replace("", "0").astype(int).max() if len(kayitli(y)) else 0) + 1
    kod = secrets.token_hex(4)
    y["parti_md"].write_text(parti_metni(p, no, kod, y["cevap"].relative_to(y["kok"]).as_posix()), encoding="utf-8")
    y["parti_json"].write_text(json.dumps(dict(no=no, kod=kod, ids=list(p["id"]), verildi=time.time())),
                               encoding="utf-8")
    if y["cevap"].exists():
        y["cevap"].unlink()
    print(y["parti_md"].read_text(encoding="utf-8"))
    print(f"Kalan: {len(kalan)} çift ({kalan['kume'].value_counts().to_dict()})")
    return "verildi"


def _bolumle(cevap_md):
    """'### ÇİFT <id>' başlıklarına göre {id: metin}; ilk satırdaki KOD."""
    kod = re.search(r"KOD\s*:\s*([0-9a-f]+)", cevap_md.split("###", 1)[0], re.I)
    bol = re.split(r"^###\s*ÇİFT\s+(\S+)\s*$", cevap_md, flags=re.M)
    return (kod.group(1) if kod else None), {bol[i]: bol[i + 1].strip() for i in range(1, len(bol), 2)}


def _sozcukler(metin):
    return {w for w in re.findall(r"\w+", kucuk(metin)) if len(w) >= 5 and not w.isdigit()}


def _bolum(kucuk_metin, bas, son):
    i = kucuk_metin.find(bas)
    j = kucuk_metin.find(son, i + 1) if son else -1
    return (i, j if j != -1 else len(kucuk_metin)) if i != -1 else None


def cevabi_dogrula(cevap, a, b):
    """Hata listesi (boşsa geçerli) ve karar (True=EVET)."""
    h = []
    k = kucuk(cevap)
    satirlar = [s for s in cevap.strip().splitlines() if s.strip()]
    if len(cevap) < 250:
        h.append("cevap çok kısa (rubrik bölümleri yazılmamış)")
    ca, cb, fk = _bolum(k, "çerçeve a", "çerçeve b"), _bolum(k, "çerçeve b", "farklar"), _bolum(k, "farklar", None)
    if not (ca and cb and fk):
        h.append("ÇERÇEVE A / ÇERÇEVE B / FARKLAR bölümlerinden biri yok")
    if not satirlar or not _KARAR.search(kucuk(satirlar[-1])):
        h.append("son satır 'KARAR: EVET' ya da 'KARAR: HAYIR' değil")
    karar = hakem_karari(cevap)
    if ca and cb and fk:
        for ad, (i, j), kaynak in (("A", ca, a), ("B", cb, b)):
            ortak = _sozcukler(k[i:j]) & _sozcukler(kaynak)
            if len(ortak) < min(3, len(_sozcukler(kaynak))):
                h.append(f"ÇERÇEVE {ad} {ad} cümlesinin sözcüklerini anmıyor (çift bizzat okunmamış)")
        sonuc = len(re.findall(r"sonuç\s*:", k[fk[0]:fk[1]]))
        if not karar and sonuc == 0:
            h.append("KARAR: HAYIR ama FARKLAR'da 'SONUÇ:' satırı yok (rubriğe aykırı)")
        if karar and sonuc > 0:
            h.append("KARAR: EVET ama FARKLAR'da 'SONUÇ:' satırı var (rubriğe aykırı)")
    return h, karar


def _gerekce(cevap):
    k = kucuk(cevap)
    i = k.rfind("farklar")
    j = k.rfind("karar")
    metin = cevap[i:j] if i != -1 and j > i else cevap
    return re.sub(r"\s+", " ", metin).strip()[:600]


def kaydet(y=None, simdi=None):
    y = y or yollar()
    if not y["parti_json"].exists():
        print("Açık parti yok. Önce `sonraki` çalıştır.")
        return False
    parti = json.loads(y["parti_json"].read_text(encoding="utf-8"))
    sure = (simdi or time.time()) - parti["verildi"]
    if not y["cevap"].exists():
        print(f"{y['cevap']} yok.")
        return False
    kod, cevaplar = _bolumle(y["cevap"].read_text(encoding="utf-8"))
    hatalar = []
    if kod != parti["kod"]:
        hatalar.append(f"KOD eşleşmiyor (beklenen {parti['kod']}, gelen {kod})")
    if sure < EN_AZ_SURE_SN:
        hatalar.append(f"parti {sure:.0f} sn'de cevaplandı; çiftler betikle değil, tek tek rubrikle değerlendirilmeli")
    eksik = [i for i in parti["ids"] if i not in cevaplar]
    fazla = [i for i in cevaplar if i not in parti["ids"]]
    if eksik or fazla:
        hatalar.append(f"çift kimlikleri uymuyor: eksik {eksik[:5]}, fazla {fazla[:5]}")
    gorulen = {}
    for i, c in cevaplar.items():
        n = re.sub(r"\s+", " ", kucuk(c))
        if n in gorulen:
            hatalar.append(f"{i}: {gorulen[n]} ile birebir aynı cevap")
        gorulen.setdefault(n, i)
    k = kuyruk(y).set_index("id")
    onceki = _diger_gecis_cevaplari(y)
    satirlar = []
    for i in parti["ids"]:
        if i not in cevaplar:
            continue
        r = k.loc[i]
        h, karar = cevabi_dogrula(cevaplar[i], r["original"], r["simplified"])
        hatalar += [f"{i}: {x}" for x in h]
        for g, eski in onceki.get(_cift_anahtari(r), []):
            if difflib.SequenceMatcher(None, kucuk(eski), kucuk(cevaplar[i])).ratio() >= KOPYA_ESIGI:
                hatalar.append(f"{i}: geçiş {g}'deki cevabın kopyası; çifti sıfırdan, kendi sözcüklerinle değerlendir")
                break
        satirlar.append(dict(kume=r["kume"], id=i, kaynak_set=r["kaynak_set"], kaynak_id=r["kaynak_id"],
                             kanun=r["kanun"], madde=r["madde"], uretici=r["uretici"],
                             karar="EVET" if karar else "HAYIR", gerekce=_gerekce(cevaplar[i]), cevap=cevaplar[i],
                             parti=parti["no"], sure_sn=round(sure), zaman=time.strftime("%Y-%m-%d %H:%M:%S")))
    if hatalar:
        print("KAYDEDİLMEDİ. Düzelt ve yeniden `kaydet` çalıştır:")
        print("\n".join(f"- {x}" for x in hatalar[:40]))
        return False
    yeni = not y["cikti"].exists()
    with open(y["cikti"], "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUTUNLAR)
        if yeni:
            w.writeheader()
        w.writerows(satirlar)
        f.flush()
        os.fsync(f.fileno())
    y["parti_json"].unlink()
    y["cevap"].unlink()
    ev = sum(s["karar"] == "EVET" for s in satirlar)
    print(f"KAYDEDİLDİ: parti {parti['no']}, {len(satirlar)} çift (EVET {ev}, HAYIR {len(satirlar) - ev}). "
          f"Sıradaki için `sonraki` çalıştır.")
    return True


def _cift_anahtari(r):
    return (str(r["kume"]), str(r["kaynak_set"]), str(r["kaynak_id"]), str(r["uretici"]))


def _diger_gecis_cevaplari(y):
    """{çift anahtarı: [(geçiş, cevap), ...]} diğer geçişlerin kayıtlarından."""
    sonuc = {}
    for f in sorted(y["cikti"].parent.glob("harici_gemini_v2*.csv")):
        m = re.fullmatch(r"harici_gemini_v2(?:_gecis(\d+))?\.csv", f.name)
        if not m or f == y["cikti"]:
            continue
        g = int(m.group(1) or 1)
        for r in pd.read_csv(f, keep_default_na=False, dtype=str).to_dict("records"):
            sonuc.setdefault(_cift_anahtari(r), []).append((g, r["cevap"]))
    return sonuc


def durum(y=None):
    y = y or yollar()
    k, r = kuyruk(y), kayitli(y)
    for kume, g in k.groupby("kume", sort=False):
        print(f"{kume}: {int(g['id'].isin(set(r['id'])).sum())}/{len(g)}")
    print(f"Açık parti: {'var' if y['parti_json'].exists() else 'yok'}; onay: {'var' if y['onay'].exists() else 'yok'}")


def rapor(y=None):
    """a1 kalibrasyonu: zincir = kural (hepsi geçti) + çerçeve + liste. Etiket burada okunur; ajan çalıştırmaz."""
    y = y or yollar()
    r = kayitli(y)
    r = r[r["kume"] == "kalibrasyon"]
    g = pd.read_csv(y["gelistirme"], keep_default_na=False)
    g = g[g["kaynak_set"] == "a1"].copy()
    l = pd.read_csv(y["liste"], keep_default_na=False, usecols=["kaynak_set", "kaynak_id", "uretici", "simplified", "liste"])
    l["kaynak_id"] = l["kaynak_id"].astype(g["kaynak_id"].dtype)
    g = g.merge(l, on=["kaynak_set", "kaynak_id", "uretici", "simplified"], how="left", validate="1:1")
    r = r.assign(kaynak_id=r["kaynak_id"].astype(g["kaynak_id"].dtype))
    g = g.merge(r[["kaynak_id", "uretici", "karar"]], on=["kaynak_id", "uretici"], how="inner", validate="1:1")
    ilk = yollar(y["kok"], 1)
    if y["gecis"] > 1 and ilk["cikti"].exists():
        r1 = kayitli(ilk)
        r1 = r1[r1["kume"] == "kalibrasyon"].rename(columns={"karar": "karar1"})
        r1 = r1.assign(kaynak_id=r1["kaynak_id"].astype(g["kaynak_id"].dtype))
        g = g.merge(r1[["kaynak_id", "uretici", "karar1"]], on=["kaynak_id", "uretici"], how="left", validate="1:1")
    hat, liste = g["hata"] == "evet", g["liste"].astype(str).eq("True")

    def satir(ad, m, cerceve):
        kab = m & cerceve & liste
        return (f"{ad:28s} yakalama {int((~kab & hat & m).sum())}/{int((hat & m).sum())}  "
                f"haksız ret {int((~kab & ~hat & m).sum())}/{int((~hat & m).sum())}  "
                f"kalan {int((kab & hat).sum())}/{int(kab.sum())}")

    tum = pd.Series(True, index=g.index)
    olcul = g["gm_v2_hata"].eq(0)
    print(f"Kalibrasyon kaydı: {len(g)} a1 çifti")
    print(satir(f"Antigravity geçiş {y['gecis']} (tümü)", tum, g["karar"].eq("EVET")))
    if "karar1" in g:
        print(satir("Geçiş 1 (aynı satırlar)", tum, g["karar1"].eq("EVET")))
        print(satir(f"Geçiş 1 ve {y['gecis']} ikisi de EVET", tum, g["karar1"].eq("EVET") & g["karar"].eq("EVET")))
        print(f"Geçişler arası uyum: {int(g['karar1'].eq(g['karar']).sum())}/{len(g)}")
    print(satir("Antigravity (API ölçülenler)", olcul, g["karar"].eq("EVET")))
    print(satir("Gemini API (aynı satırlar)", olcul, g["gm_v2_hayir"].eq(0)))
    m = olcul
    uy = (g["karar"].eq("EVET") == g["gm_v2_hayir"].eq(0))[m]
    print(f"API ile çerçeve kararı uyumu: {int(uy.sum())}/{int(m.sum())}")
    print("Referans (Gemini API, 248 a1): yakalama 22/23, haksız ret 46/225, kalan 1/180.")


def onayla(y=None):
    y = y or yollar()
    y["onay"].write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " kullanıcı onayı\n", encoding="utf-8")
    print("Onaylandı: dış üretim partileri açıldı.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", choices=["sonraki", "kaydet", "durum", "rapor", "onayla"])
    ap.add_argument("--gecis", type=int, default=1, help="bağımsız değerlendirme turu (1, 2, ...)")
    a = ap.parse_args()
    {"sonraki": sonraki, "kaydet": kaydet, "durum": durum, "rapor": rapor, "onayla": onayla}[a.komut](yollar(gecis=a.gecis))
