"""
Sentetik veri kalite denetimi (spec S19, uygulama sırası adım 5).

  hazirla      : Kabul edilen çiftlerden 150, hakemin reddettiği (red_nedeni = hakem_anlam) adaylardan 50 çift seçer.
                 Seçim kanunlara dengeli dağılır, seed sabittir. İki grup karıştırılıp tek dosyaya yazılır ve
                 hangi satırın hangi gruptan geldiği ayrı anahtar dosyasında tutulur. İşaretlerken grup görünmez,
                 böylece kabul/ret bilgisi kararı etkilemez.
  degerlendir  : İşaretlenen dosyayı anahtarla birleştirir, oranları hesaplar ve S19 kararını yazar.

İşaretleme (data/processed/kalite_denetimi.csv):
  hata : EVET  = sade metin kaynağın anlamını değiştirmiş (koşul, istisna, süre, sayı, ceza, atıf, olumsuzluk,
                 eksik ya da eklenmiş hüküm).
         HAYIR = anlam korunmuş (üslup kusuru anlam hatası sayılmaz; gerekirse `not` sütununa yazın).
  not  : serbest açıklama.

Karar (S19):
  - Kabul edilenlerde anlam hatası oranı %5'i aşarsa veri eğitime girmez (istem veya hakem düzeltilir).
  - Reddedilenlerde hata = HAYIR olanlar haksız rettir; oran yalnızca not edilir.

Kullanım:
  python scripts/kalite_denetimi.py hazirla
  python scripts/kalite_denetimi.py degerlendir
  İkinci denetim (istem sürümü 3, S28 sonrası; ilk denetimin dosyalarına dokunmaz):
  python scripts/kalite_denetimi.py hazirla --etiket v3 --kabul-dosyasi sentetik_modern_sade_v3_ek.csv
         --kabul 200 --ret 0 --orneklem rastgele
  python scripts/kalite_denetimi.py degerlendir --etiket v3
"""
import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from sade_filtreler import kucuk  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

P = os.path.join(ROOT, "data", "processed")


def yollar(etiket: str) -> dict:
    """Denetim ve anahtar dosyaları. Etiketsiz: ilk denetim (istem sürümü 2); etiketli: ör. _v3 (ayrı dosya,
    önceki işaretlemelerin üzerine yazılmaz)."""
    ek = f"_{etiket}" if etiket else ""
    return {"denetim": os.path.join(P, f"kalite_denetimi{ek}.csv"),
            "anahtar": os.path.join(P, f"kalite_denetimi_anahtar{ek}.csv")}


def wilson_araligi(k: int, n: int, z: float = 1.96) -> tuple:
    """k/n oranı için %95 Wilson güven aralığı."""
    p = k / n
    merkez = (p + z * z / (2 * n)) / (1 + z * z / n)
    yari = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, merkez - yari), min(1.0, merkez + yari)


GRUP_KABUL = "kabul"
GRUP_RET = "hakem_ret"
MAX_HATA_ORANI = 0.05


def oran_tablosu(df: pd.DataFrame, sutun: str) -> pd.DataFrame:
    """`sutun` grupları için hata sayısı, n, oran ve %95 Wilson aralığı; hata oranına göre artan sıralı.
    `df["hata"]` bool olmalı."""
    satir = []
    for g, x in df.groupby(sutun):
        h, n = int(x["hata"].sum()), len(x)
        alt, ust = wilson_araligi(h, n)
        satir.append({sutun: g, "hata": h, "n": n, "oran": h / n, "alt": alt, "ust": ust})
    return pd.DataFrame(satir).set_index(sutun).sort_values(["oran", "n"], ascending=[True, False])


def dengeli_ornekle(df: pd.DataFrame, n: int, seed: int, sutun: str = "kanun") -> pd.DataFrame:
    """`sutun` değerlerine olabildiğince eşit dağılan n satır. Az satırı olan grup tamamen alınır, kalan kota
    diğer gruplara paylaştırılır. n satırdan fazlaysa tümü döner."""
    if n <= 0:
        return df.head(0)
    sayim = df[sutun].value_counts()
    kota = {k: 0 for k in sayim.index}
    kalan = min(n, len(df))
    while kalan:
        acik = [k for k in sorted(kota, key=lambda k: (kota[k], -sayim[k], k)) if kota[k] < sayim[k]]
        pay = max(1, kalan // len(acik))
        for k in acik:
            ek = min(pay, sayim[k] - kota[k], kalan)
            kota[k] += ek
            kalan -= ek
            if not kalan:
                break
    parcalar = [df[df[sutun] == k].sample(q, random_state=seed) for k, q in kota.items() if q]
    return pd.concat(parcalar)


def hazirla(args) -> None:
    y = yollar(args.etiket)
    DENETIM, ANAHTAR = y["denetim"], y["anahtar"]
    if os.path.exists(DENETIM) and not args.uzerine_yaz:
        raise SystemExit(f"{DENETIM} zaten var (işaretlemeniz silinmesin diye yazılmadı). "
                         "Bilerek yeniden üretmek için --uzerine-yaz kullanın.")
    kabul = pd.read_csv(os.path.join(P, args.kabul_dosyasi))
    if args.orneklem == "rastgele":   # veri setinin kanun dağılımını yansıtır (genel hata oranı tahmini)
        k = kabul.sample(min(args.kabul, len(kabul)), random_state=args.seed)
    else:
        k = dengeli_ornekle(kabul, args.kabul, args.seed)
    k = k.assign(grup=GRUP_KABUL, red_nedeni="")
    r = k.head(0)
    if args.ret:
        ham = pd.read_csv(os.path.join(P, args.ham_dosyasi))
        # Hakem reddi: kural filtresinden geçip hakemin reddettiği adaylar, kaynak başına tek aday. Kaynağın başka
        # bir adayı kabul edilmiş olabilir; incelenen sade metin farklı olduğu için bu satırlar dışlanmaz.
        ret = (ham[ham["red_nedeni"] == "hakem_anlam"]
               .sample(frac=1.0, random_state=args.seed)
               .drop_duplicates("original"))
        r = dengeli_ornekle(ret, args.ret, args.seed).assign(grup=GRUP_RET)
    if len(k) < args.kabul or len(r) < args.ret:
        print(f"UYARI: istenen {args.kabul}+{args.ret}, bulunan {len(k)}+{len(r)}")

    secim = (pd.concat([k, r], ignore_index=True)
             .sample(frac=1.0, random_state=args.seed).reset_index(drop=True))
    secim.insert(0, "id", range(1, len(secim) + 1))
    secim["hata"] = ""
    secim["not"] = ""
    # utf-8-sig: Excel ve Google Sheets Türkçe karakterleri doğru açsın
    secim[["id", "kanun", "madde", "original", "simplified", "hata", "not"]].to_csv(
        DENETIM, index=False, encoding="utf-8-sig")
    anahtar_sutun = ["id", "grup", "red_nedeni", "kanun", "madde"] + (["kopya_orani"] if "kopya_orani" in secim else [])
    secim[anahtar_sutun].to_csv(ANAHTAR, index=False)

    print(f"Yazıldı: {DENETIM} ({len(secim)} satır)\nAnahtar: {ANAHTAR}")
    print(pd.crosstab(secim["kanun"], secim["grup"], margins=True).to_string())


def _evet_hayir(s: str) -> str:
    s = kucuk(str(s)).strip()
    return {"evet": "evet", "e": "evet", "hayır": "hayır", "hayir": "hayır", "h": "hayır"}.get(s, "")


def degerlendir(args) -> None:
    y = yollar(args.etiket)
    DENETIM, ANAHTAR = y["denetim"], y["anahtar"]
    for yol in (DENETIM, ANAHTAR):
        if not os.path.exists(yol):
            raise SystemExit(f"{yol} yok. Önce: python scripts/kalite_denetimi.py hazirla")
    # sep=None: Excel'in Türkçe ayarı ';' ile kaydedebilir
    d = pd.read_csv(DENETIM, sep=None, engine="python", dtype=str, encoding="utf-8-sig").fillna("")
    a = pd.read_csv(ANAHTAR, dtype={"id": str})
    d = d.merge(a.drop(columns=["kanun", "madde"]), on="id", how="left", validate="one_to_one")
    if d["grup"].isna().any():
        raise SystemExit("Denetim dosyasındaki bazı id'ler anahtarda yok; id sütununu değiştirmeyin.")
    d["karar"] = d["hata"].map(_evet_hayir)
    bos = d[d["karar"] == ""]
    if len(bos):
        raise SystemExit(f"{len(bos)} satırda `hata` EVET/HAYIR değil (id: {', '.join(bos['id'][:15])}"
                         f"{' ...' if len(bos) > 15 else ''}).")

    k = d[d["grup"] == GRUP_KABUL]
    r = d[d["grup"] == GRUP_RET]
    hata = int((k["karar"] == "evet").sum())
    haksiz = int((r["karar"] == "hayır").sum())
    oran = hata / len(k)
    alt, ust = wilson_araligi(hata, len(k))
    print(f"Kabul edilen: {len(k)} çift, anlam hatası {hata} (%{100 * oran:.1f}; %95 GA %{100 * alt:.1f}–%{100 * ust:.1f}; "
          f"eşik %{100 * MAX_HATA_ORANI:.0f})")
    if len(r):
        print(f"Hakem reddi : {len(r)} çift, haksız ret {haksiz} (%{100 * haksiz / len(r):.1f})")
    if "kopya_orani" in k:   # S28: 0,70 < kopya ≤ 0,80 bandı yeni kabul edildi
        bant = pd.cut(pd.to_numeric(k["kopya_orani"]), [-1, 0.70, 1.0], labels=["kopya ≤ 0,70", "kopya > 0,70"])
        print("\nKopya bandına göre hata:")
        print(k.assign(h=k["karar"] == "evet", bant=bant).groupby("bant", observed=False)["h"]
              .agg(["sum", "count"]).to_string())
    if "uretici" in k:   # Aşama 1 (spec S30): üretici karşılaştırması
        t = oran_tablosu(k.assign(hata=k["karar"] == "evet"), "uretici")
        print("\nÜreticiye göre hata (kabul edilen çiftlerde; düşükten yükseğe):")
        for g, r in t.iterrows():
            print(f"  {g:14s} {r['hata']:3.0f}/{r['n']:.0f}  %{100 * r['oran']:.1f}  (%95 GA %{100 * r['alt']:.1f}–%{100 * r['ust']:.1f})")
    print("\nKabul edilenlerde kanuna göre hata:")
    print(k.assign(h=k["karar"] == "evet").groupby("kanun")["h"].agg(["sum", "count"]).to_string())
    hatali = k[k["karar"] == "evet"]
    if len(hatali):
        print("\nHatalı kabul satırları:")
        for _, x in hatali.iterrows():
            print(f"\n[{x['id']}] {x['kanun']} md.{x['madde']} | not: {x['not']}\nKANUN: {x['original']}\nSADE : {x['simplified']}")
    print("\nKARAR: " + ("GEÇTİ, veri eğitime girebilir." if oran <= MAX_HATA_ORANI else
                        "KALDI, veri eğitime girmez; istem veya hakem düzeltilmeli (spec adım 3)."))


def main() -> None:
    ap = argparse.ArgumentParser()
    alt = ap.add_subparsers(dest="komut", required=True)
    h = alt.add_parser("hazirla")
    h.add_argument("--kabul", type=int, default=150)
    h.add_argument("--ret", type=int, default=50)
    h.add_argument("--seed", type=int, default=42)
    h.add_argument("--uzerine-yaz", action="store_true")
    h.add_argument("--etiket", default="", help="Dosya adı eki (ör. v3 -> kalite_denetimi_v3.csv)")
    h.add_argument("--kabul-dosyasi", default="sentetik_modern_sade.csv", help="data/processed altında")
    h.add_argument("--ham-dosyasi", default="sentetik_modern_ham.csv", help="data/processed altında")
    h.add_argument("--orneklem", choices=["dengeli", "rastgele"], default="dengeli",
                   help="dengeli: kanunlara eşit; rastgele: veri setindeki kanun dağılımıyla")
    g = alt.add_parser("degerlendir")
    g.add_argument("--etiket", default="")
    args = ap.parse_args()
    {"hazirla": hazirla, "degerlendir": degerlendir}[args.komut](args)


if __name__ == "__main__":
    main()
