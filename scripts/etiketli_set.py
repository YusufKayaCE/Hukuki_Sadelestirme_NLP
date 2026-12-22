"""
Elle işaretlenmiş çiftleri tek bir hakem setinde birleştirir ve geliştirme/ayrılmış olarak böler (spec S33).

Kaynaklar (data/processed):
  - hakem_kalibrasyon.csv        : ilk kalite denetimi (istem sürümü 2), 200 çift
  - kalite_denetimi_v3.csv       : ikinci kalite denetimi (istem sürümü 3), 200 çift (+ anahtar: kopya oranı)

Bölme: Aynı (kanun, madde) iki bölüme düşmez (aynı cümlenin farklı sadeleştirmeleri ayrılmış sete sızmasın).
Katmanlar: (maddede hatalı çift var mı, kaynak set v2/v3). Hatalı katmanlarda hatalı çift sayısı yarıya bölünür;
böylece iki bölümde hem toplam hata hem de v3 türü hata sayısı dengelidir.
  - gelistirme : hakem istemleri bu sette ayarlanır, istenildiği kadar ölçülür
  - ayrilmis   : yalnızca son hakem zinciri seçildiğinde BİR KEZ ölçülür (aşırı uyumu görmek için)

Etiket düzeltmeleri (Aşama 2 hakemliği): DUZELTMELER'deki dosyalar (asama1/etiket_itiraz.csv,
asama2/etiket_itiraz_2.csv) varsa, `yeni_hata` dolu satırlar BÖLMEDEN ve a1 eklendikten SONRA, sırayla uygulanır
(bölme ilk etiketlerle yapılır, düzeltme bölümleri kaydırmaz). Yalnız geliştirme satırları düzeltilebilir;
ayrılmış sete düzeltme gelirse durur.

Aşama 1 kör işaretlemesi (kalite_denetimi_uretici.csv + anahtar) varsa kaynak_set "a1" olarak yalnız geliştirmeye
eklenir (bölmeye girmez; v1 zincirinden geçmiş seçilmiş örneklem).

Çıktı: data/processed/hakem_etiketli.csv
  (kaynak_set, kaynak_id, kanun, madde, original, simplified, hata [evet/hayır], not, bolum, ilk_hata, uretici)
Kullanım: python scripts/etiketli_set.py
Testler: tests/test_etiketli_set.py
"""
import os
import sys

import numpy as np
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
CIKTI = os.path.join(P, "hakem_etiketli.csv")
DUZELTMELER = [os.path.join(P, "asama1", "etiket_itiraz.csv"), os.path.join(P, "asama2", "etiket_itiraz_2.csv")]
ASAMA1_ISARETLI = os.path.join(P, "kalite_denetimi_uretici.csv")
ASAMA1_ANAHTAR = os.path.join(P, "kalite_denetimi_anahtar_uretici.csv")
GELISTIRME = "gelistirme"
AYRILMIS = "ayrilmis"


def madde_grubuyla_bol(df: pd.DataFrame, oran: float, seed: int, katman_sutunu: str = None) -> pd.DataFrame:
    """Her (kanun, madde) grubunu tek bölüme atar. Katman: (grupta hata var mı, `katman_sutunu` değeri).
    Hatalı katmanlarda HATALI satır sayısı, hatasız katmanlarda satır sayısı yaklaşık `oran` ile bölünür."""
    rng = np.random.default_rng(seed)
    d = df.assign(_g=list(zip(df["kanun"], df["madde"])), _h=df["hata"] == "evet")
    agirlik, katman = {}, {}
    for g, x in d.groupby("_g", sort=True):
        hatali = bool(x["_h"].any())
        temsil = x[x["_h"]] if hatali else x
        katman[g] = (hatali, temsil[katman_sutunu].iloc[0] if katman_sutunu else None)
        agirlik[g] = int(x["_h"].sum()) if hatali else len(x)
    bolum = {}
    for k in sorted(set(katman.values()), key=str):
        gruplar = [g for g in sorted(katman) if katman[g] == k]
        sira = [gruplar[i] for i in rng.permutation(len(gruplar))]
        hedef, dolu = oran * sum(agirlik[g] for g in sira), 0
        for g in sira:
            # Grubu eklemek hedefe olan uzaklığı azaltıyorsa geliştirmeye, yoksa ayrılmışa
            if abs(dolu + agirlik[g] - hedef) <= abs(dolu - hedef):
                bolum[g], dolu = GELISTIRME, dolu + agirlik[g]
            else:
                bolum[g] = AYRILMIS
    return df.assign(bolum=[bolum[g] for g in d["_g"]])


def _evet_hayir(s) -> str:
    s = kucuk(str(s)).strip()
    return {"evet": "evet", "e": "evet", "hayır": "hayır", "hayir": "hayır", "h": "hayır"}.get(s, "")


def duzeltmeleri_uygula(b: pd.DataFrame, duz: pd.DataFrame) -> pd.DataFrame:
    """`yeni_hata` dolu düzeltmeleri (kaynak_set, kaynak_id) ile uygular; ilk etiket `ilk_hata` sütununda kalır."""
    b = b.copy()
    if "ilk_hata" not in b:
        b["ilk_hata"] = b["hata"]
    for r in duz.fillna("").itertuples():
        if not str(r.yeni_hata).strip():
            continue
        yeni = _evet_hayir(r.yeni_hata)
        if not yeni:
            raise SystemExit(f"Geçersiz yeni_hata ({r.kaynak_set} {r.kaynak_id}): {r.yeni_hata!r}")
        m = (b["kaynak_set"] == r.kaynak_set) & (b["kaynak_id"].astype(int) == int(r.kaynak_id))
        if m.sum() != 1:
            raise SystemExit(f"Düzeltme eşleşmedi: {r.kaynak_set} {r.kaynak_id}")
        if (b.loc[m, "bolum"] != GELISTIRME).any():
            raise SystemExit(f"Ayrılmış sete düzeltme yapılamaz: {r.kaynak_set} {r.kaynak_id}")
        b.loc[m, "hata"] = yeni
        if str(r.yeni_not).strip():
            eski = b.loc[m, "not"].iloc[0]
            b.loc[m, "not"] = (f"{eski} | " if eski else "") + f"[hakemlik] {str(r.yeni_not).strip()}"
    return b


def asama1_ekle(b: pd.DataFrame, isaretli: pd.DataFrame, anahtar: pd.DataFrame) -> pd.DataFrame:
    """Aşama 1 kör işaretlemesini (v1 zincirinin kabul ettiği çiftler) kaynak_set "a1" olarak GELİŞTİRME'ye ekler.
    Bu çiftler bölmeye girmez: hepsi zincirden geçmiş olduğundan seçilmiş bir örneklemdir; hakemin v1'in
    kaçırdığı hataları yakalayıp yakalamadığını ölçmek için kullanılır. Maddesi ayrılmış sette olan çift varsa durur."""
    a = isaretli.merge(anahtar[["id", "uretici"]], on="id", how="left")
    ayrilmis = set(zip(b.loc[b["bolum"] == AYRILMIS, "kanun"], b.loc[b["bolum"] == AYRILMIS, "madde"]))
    cakisan = [(k, m) for k, m in zip(a["kanun"], a["madde"]) if (k, m) in ayrilmis]
    if cakisan:
        raise SystemExit(f"Aşama 1 çiftlerinin maddesi ayrılmış sette: {cakisan[:5]}")
    hata = a["hata"].map(_evet_hayir)
    if (hata == "").any():
        raise SystemExit("Aşama 1 işaretlemesinde EVET/HAYIR olmayan satır var.")
    yeni = pd.DataFrame({"kaynak_set": "a1", "kaynak_id": a["id"], "kanun": a["kanun"], "madde": a["madde"],
                         "original": a["original"], "simplified": a["simplified"], "hata": hata,
                         "not": a["not"].fillna(""), "bolum": GELISTIRME, "ilk_hata": hata, "uretici": a["uretici"]})
    return pd.concat([b.assign(uretici=b.get("uretici", "")), yeni], ignore_index=True)


def main() -> None:
    v2 = pd.read_csv(os.path.join(P, "hakem_kalibrasyon.csv"))
    v2 = v2.assign(kaynak_set="v2", kaynak_id=v2["id"])
    v3 = pd.read_csv(os.path.join(P, "kalite_denetimi_v3.csv"), sep=None, engine="python", encoding="utf-8-sig")
    v3 = v3.assign(kaynak_set="v3", kaynak_id=v3["id"])
    df = pd.concat([v2, v3], ignore_index=True)
    df["hata"] = df["hata"].map(_evet_hayir)
    if (df["hata"] == "").any():
        raise SystemExit("Bazı satırlarda hata EVET/HAYIR değil.")
    df["not"] = df["not"].fillna("")
    b = madde_grubuyla_bol(df, oran=0.5, seed=42, katman_sutunu="kaynak_set")
    b["ilk_hata"] = b["hata"]
    if os.path.exists(ASAMA1_ISARETLI):
        b = asama1_ekle(b, pd.read_csv(ASAMA1_ISARETLI, sep=None, engine="python", encoding="utf-8-sig"),
                        pd.read_csv(ASAMA1_ANAHTAR))
        print(f"Aşama 1 işaretlemesi geliştirmeye eklendi: {int((b['kaynak_set'] == 'a1').sum())} çift")
    for yol in DUZELTMELER:
        if os.path.exists(yol):
            onceki = int((b["hata"] != b["ilk_hata"]).sum())
            b = duzeltmeleri_uygula(b, pd.read_csv(yol, encoding="utf-8-sig", dtype=str))
            print(f"Düzeltme uygulandı: {int((b['hata'] != b['ilk_hata']).sum()) - onceki} etiket değişti ({yol})")
    sutun = ["kaynak_set", "kaynak_id", "kanun", "madde", "original", "simplified", "hata", "not", "bolum", "ilk_hata",
             "uretici"]
    b[sutun].to_csv(CIKTI, index=False)
    print(f"Yazıldı: {CIKTI} ({len(b)} çift)")
    print(pd.crosstab([b["bolum"], b["kaynak_set"]], b["hata"], margins=True).to_string())


if __name__ == "__main__":
    main()
