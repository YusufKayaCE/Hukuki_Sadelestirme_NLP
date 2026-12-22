"""
Dış bir ajanla (sohbet/CLI modeli) sentetik sade veri üretimi için yardımcı: sıradaki kaynak cümleleri verir,
üretilen sade metinleri bu projenin kurallarıyla (sade_filtreler.kontrol) denetler, kabul ve retleri dosyaya yazar.
Ajan kaynak UYDURMAZ: cümleler modern_cumle_havuzu.csv + modern_cumle_havuzu_ek.csv'den gelir (kesik bentler hariç).

Kaynak kimliği: iki havuz bu sırayla birleştirilir, kaynak_id = satır sırası (0'dan). Havuz dosyaları değişirse
kimlikler kayar; bu yüzden çıktıya kaynak cümle de yazılır ve ekle komutu cümleyi kimlikle eşleştirerek alır.

Dosyalar (--klasor, varsayılan Bakteri_Analiz):
  sentetik_uretim_v2.csv : kabul edilen çiftler (kaynak_set, kaynak_id, kanun, madde, original, simplified, deneme)
  sentetik_red.csv       : reddedilen denemeler (kaynak_id, deneme, neden, simplified)

Komutlar:
  python harici_uretim.py sira [--adet 30]   -> sıradaki cümleler (önce tekrar denenecek retler, sonra yeniler)
  python harici_uretim.py ekle toplu.csv     -> toplu.csv (kaynak_id, simplified) denetlenir, dosyalara eklenir
  python harici_uretim.py durum              -> sayılar
  python harici_uretim.py geri_al            -> kurala ("bolme") aykırı kabulleri ayıklar, yeniden denenmek üzere
                                                sıraya koyar (ajan DURMUŞKEN çalıştırın; yedek alınır)
Kural: bir kaynak en çok MAX_DENEME kez denenir. Hedef HEDEF kabul.
Ek ret (yalnız bu betikte, "bolme"): KISA_KAYNAK sözcükten kısa ve ';' içermeyen tek hükümlü kaynağı daha çok cümleye
bölen sade. İlk 138 dış üretimde bu bölmelerin çoğu kaynakta olmayan bir sonuç ekliyor ya da koşulu iddiaya
çeviriyordu ("özel izin şarttır. Bu durumda ...").
Testler: tests/test_harici_uretim.py
"""
import argparse
import csv
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from modern_cumle_havuzu import kesik_kaynak  # noqa: E402
from sade_filtreler import kontrol  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

HAVUZLAR = [os.path.join(ROOT, "data", "processed", f) for f in ("modern_cumle_havuzu.csv", "modern_cumle_havuzu_ek.csv")]
VARSAYILAN_KLASOR = os.path.join(os.path.dirname(ROOT), "Bakteri_Analiz")
KABUL_ADI, RED_ADI = "sentetik_uretim_v2.csv", "sentetik_red.csv"
KABUL_SUTUN = ["kaynak_set", "kaynak_id", "kanun", "madde", "original", "simplified", "deneme"]
RED_SUTUN = ["kaynak_id", "deneme", "neden", "simplified"]
MAX_DENEME = 3
HEDEF = 5000
KISA_KAYNAK = 25
KAYNAK_SET = "harici_v2"

IPUCU = {
    "bicim": "Tek paragraf, nokta ile bitsin; başlık, yıldız, 'Sade:' gibi etiket ya da açıklama yazma.",
    "sayi": "Sayılar ve süreler kaynakla birebir aynı olmalı (eksik, fazla ya da değişmiş sayı var).",
    "olumsuzluk": "Olumsuz ifade sayısı kaynakla aynı olmalı (bir olumsuzluk düşmüş ya da eklenmiş).",
    "terim": "Korunması gereken bir hukuk terimi düşmüş ya da yanlış karşılıkla değiştirilmiş; terimi aynen bırak.",
    "kip": "Kip değişmiş (izin / zorunluluk / yasak); 'yapabilir' ile 'yapar' birbirine dönmemeli.",
    "kapsam": "Kapsam sözcüğü düşmüş (yalnızca, ancak, en az, hariç, dahil ...); geri koy.",
    "uzunluk": "Uzunluk oranı aralık dışı: sade metin kaynağın 0,5 ile 1,4 katı sözcük olmalı.",
    "kopya": "Kaynağa fazla benziyor: yalnız sözcük değiştirme, cümleyi böl, yapıyı günlük dile çevir.",
    "icerik": "Kaynağın içerik sözcüklerinin çoğu kaybolmuş; anlamı eksiksiz aktar.",
    "okunabilirlik": "Okunabilirlik yeterince artmadı: daha kısa cümleler ve daha yaygın sözcükler kullan.",
    "bolme": "Kısa, tek hükümlü cümleyi bölme: TEK cümle yaz, hiçbir sonuç ya da açıklama ekleme.",
}


def _cumle_sayisi(s: str) -> int:
    return len([p for p in re.split(r"(?<=[.!?])\s+", s.strip()) if p])


def gereksiz_bolme(kaynak: str, hedef: str) -> bool:
    """Kısa (KISA_KAYNAK sözcükten az), ';' içermeyen kaynağı daha çok cümleye bölen hedef."""
    return (len(kaynak.split()) < KISA_KAYNAK and ";" not in kaynak
            and _cumle_sayisi(hedef) > _cumle_sayisi(kaynak))


def kaynaklari_yukle(yollar=HAVUZLAR) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(y, keep_default_na=False) for y in yollar], ignore_index=True)
    d = d.assign(kaynak_id=range(len(d)))
    return d[[not kesik_kaynak(c) for c in d["original"]]].reset_index(drop=True)


def _oku(yol, sutunlar) -> pd.DataFrame:
    if not os.path.exists(yol):
        return pd.DataFrame(columns=sutunlar)
    return pd.read_csv(yol, keep_default_na=False, encoding="utf-8-sig")


def siradaki(kaynak: pd.DataFrame, kabul: pd.DataFrame, red: pd.DataFrame, adet: int,
             max_deneme: int = MAX_DENEME) -> pd.DataFrame:
    """Önce tekrar denenecek retler (kabul edilmemiş, deneme < max), sonra hiç denenmemiş kaynaklar.
    Sütunlar: kaynak_id, kanun, madde, deneme (bu denemenin numarası), onceki_neden, original."""
    kabul_id = set(kabul["kaynak_id"].astype(int))
    red = red[~red["kaynak_id"].astype(int).isin(kabul_id)]
    son = red.assign(kaynak_id=red["kaynak_id"].astype(int), deneme=red["deneme"].astype(int)) \
             .sort_values("deneme").groupby("kaynak_id").last()
    tekrar = son[son["deneme"] < max_deneme]
    k = kaynak.set_index("kaynak_id")
    satir = [dict(kaynak_id=i, deneme=int(r.deneme) + 1, onceki_neden=IPUCU.get(r.neden, r.neden))
             for i, r in tekrar.iterrows() if i in k.index]
    denenmis = kabul_id | set(son.index)
    for i in kaynak["kaynak_id"]:
        if len(satir) >= adet:
            break
        if i not in denenmis:
            satir.append(dict(kaynak_id=int(i), deneme=1, onceki_neden=""))
    s = pd.DataFrame(satir[:adet], columns=["kaynak_id", "deneme", "onceki_neden"])
    s = s.join(k[["kanun", "madde", "original"]], on="kaynak_id")
    return s[["kaynak_id", "kanun", "madde", "deneme", "onceki_neden", "original"]]


def degerlendir(kaynak: pd.DataFrame, kabul: pd.DataFrame, red: pd.DataFrame, toplu: pd.DataFrame):
    """toplu (kaynak_id, simplified) -> (yeni kabul satırları, yeni red satırları, atlanan kimlikler)."""
    k = kaynak.set_index("kaynak_id")
    kabul_id = set(kabul["kaynak_id"].astype(int))
    deneme_sayisi = red.assign(kaynak_id=red["kaynak_id"].astype(int)).groupby("kaynak_id").size().to_dict()
    yeni_k, yeni_r, atlanan = [], [], []
    for r in toplu.itertuples():
        i = int(r.kaynak_id)
        sade = " ".join(str(r.simplified).split())
        if i not in k.index or i in kabul_id or deneme_sayisi.get(i, 0) >= MAX_DENEME:
            atlanan.append(i)
            continue
        deneme = deneme_sayisi.get(i, 0) + 1
        src = k.loc[i]
        neden = "bolme" if gereksiz_bolme(src["original"], sade) else kontrol(src["original"], sade)
        if neden:
            yeni_r.append(dict(kaynak_id=i, deneme=deneme, neden=neden, simplified=sade))
            deneme_sayisi[i] = deneme
        else:
            yeni_k.append(dict(kaynak_set=KAYNAK_SET, kaynak_id=i, kanun=src["kanun"], madde=src["madde"],
                               original=src["original"], simplified=sade, deneme=deneme))
            kabul_id.add(i)
    return (pd.DataFrame(yeni_k, columns=KABUL_SUTUN), pd.DataFrame(yeni_r, columns=RED_SUTUN), atlanan)


def geri_al(kabul: pd.DataFrame):
    """Gereksiz bölme içeren kabuller -> (kalan kabul, yeni red satırları, geri alınanlar). Red denemesi en çok
    MAX_DENEME - 1 yazılır: geri alınan her kaynağın en az bir yeni deneme hakkı olur."""
    m = pd.Series([gereksiz_bolme(o, s) for o, s in zip(kabul["original"], kabul["simplified"])], index=kabul.index,
                  dtype=bool)
    geri = kabul[m]
    red = pd.DataFrame({"kaynak_id": geri["kaynak_id"].astype(int),
                        "deneme": [min(int(d), MAX_DENEME - 1) for d in geri["deneme"]],
                        "neden": "bolme", "simplified": geri["simplified"]}, columns=RED_SUTUN)
    return kabul[~m], red, geri


def _ekle_dosyaya(yol, df, sutunlar):
    if df.empty:
        return
    yeni = not os.path.exists(yol)
    df[sutunlar].to_csv(yol, mode="a", header=yeni, index=False, encoding="utf-8-sig" if yeni else "utf-8",
                        quoting=csv.QUOTE_NONNUMERIC)


def _durum(kaynak, kabul, red):
    kalan = siradaki(kaynak, kabul, red, adet=len(kaynak) + 1)
    return (f"Kabul: {len(kabul)} / {HEDEF} | red denemesi: {len(red)} | sırada bekleyen kaynak: {len(kalan)} "
            f"| havuz: {len(kaynak)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", choices=["sira", "ekle", "durum", "geri_al"])
    ap.add_argument("dosya", nargs="?")
    ap.add_argument("--adet", type=int, default=30)
    ap.add_argument("--klasor", default=VARSAYILAN_KLASOR)
    a = ap.parse_args()
    kabul_yol, red_yol = os.path.join(a.klasor, KABUL_ADI), os.path.join(a.klasor, RED_ADI)
    kaynak = kaynaklari_yukle()
    kabul, red = _oku(kabul_yol, KABUL_SUTUN), _oku(red_yol, RED_SUTUN)

    if a.komut == "sira":
        if len(kabul) >= HEDEF:
            print(f"HEDEF TAMAM: {len(kabul)} kabul. Üretimi durdur.")
            return
        s = siradaki(kaynak, kabul, red, a.adet)
        if s.empty:
            print(f"HAVUZ BİTTİ: denenecek kaynak kalmadı. {_durum(kaynak, kabul, red)}")
            return
        print("kaynak_id | kanun | madde | deneme | önceki ret nedeni (varsa) | cümle")
        for r in s.itertuples():
            print(f"{r.kaynak_id} | {r.kanun} | {r.madde} | {r.deneme} | {r.onceki_neden or '-'} | {r.original}")
    elif a.komut == "ekle":
        if not a.dosya:
            raise SystemExit("ekle için toplu CSV yolu gerekli (sütunlar: kaynak_id, simplified).")
        toplu = pd.read_csv(a.dosya, keep_default_na=False, encoding="utf-8-sig")
        eksik = {"kaynak_id", "simplified"} - set(toplu.columns)
        if eksik:
            raise SystemExit(f"toplu CSV'de eksik sütun: {sorted(eksik)}")
        yk, yr, atlanan = degerlendir(kaynak, kabul, red, toplu)
        _ekle_dosyaya(kabul_yol, yk, KABUL_SUTUN)
        _ekle_dosyaya(red_yol, yr, RED_SUTUN)
        print(f"Bu parti: {len(yk)} kabul, {len(yr)} red, {len(atlanan)} atlandı (bilinmeyen/kabul edilmiş/deneme dolmuş).")
        if len(yr):
            print("Ret nedenleri:", yr["neden"].value_counts().to_dict())
        kabul, red = _oku(kabul_yol, KABUL_SUTUN), _oku(red_yol, RED_SUTUN)
        print(_durum(kaynak, kabul, red))
        if len(kabul) >= HEDEF:
            print("HEDEF TAMAM. Üretimi durdur.")
    elif a.komut == "geri_al":
        kalan, yeni_red, geri = geri_al(kabul)
        if geri.empty:
            print("Geri alınacak çift yok.")
            return
        import shutil, time
        yedek = kabul_yol.replace(".csv", f"_yedek_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        shutil.copy2(kabul_yol, yedek)
        kalan[KABUL_SUTUN].to_csv(kabul_yol, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)
        _ekle_dosyaya(red_yol, yeni_red, RED_SUTUN)
        _ekle_dosyaya(os.path.join(a.klasor, "sentetik_geri_alinan.csv"), geri, KABUL_SUTUN)
        print(f"{len(geri)} çift geri alındı ve yeniden sıraya kondu. Yedek: {yedek}")
        print(_durum(kaynak, *(_oku(kabul_yol, KABUL_SUTUN), _oku(red_yol, RED_SUTUN))))
    else:
        print(_durum(kaynak, kabul, red))


if __name__ == "__main__":
    main()
