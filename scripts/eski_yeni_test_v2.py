"""
Eski→yeni kanun testi v2 (spec S38, E4 öncesi). v1 (`test_gercek.csv` eski_yeni_kanun, 213 çift) E1-E3 kararlarında
üç kez kullanıldı ve 5 kanun çiftinin hizalanan bütün maddeleri eğitim/doğrulama/teste dağıtılmış durumda. v2 hiçbir
modelin görmediği yeni kanun çiftlerinden kurulur:
  551 (Patent KHK), 554 (Endüstriyel Tasarım KHK), 556 (Marka KHK), 1995  ->  6769 Sınai Mülkiyet Kanunu, 2016
Eski metinler WIPO Lex'ten (kullanıcı onayı 2026-12-14) data/external/kanunlar/<no>.txt olarak indirildi; 6769 yerel
Hugging Face külliyatından gelir.

Yöntem v1 ile aynı (kanun_paralel_veri_indir): maddelere/cümlelere bölme, benzerlikle hizalama (eşik 0,40: v1 testinin
çoğunu oluşturan 6762-6102 ile aynı), kalite_filtresi. Eğitim filtreleri (kopya/içerik) teste uygulanmaz (v1 gibi).
`eski_yeni_temiz` = sayıları değişmeyen çift (S7; sade_veri_hazirla.sayi_bayraklari ile aynı tanım).
Not: 1995 dili 1926 kanunlarından yenidir; v2, eski→yeni dönüşümünü v1'den daha hafif ölçer ve v1 sayılarıyla
doğrudan kıyaslanmaz.

Çıktı: data/processed/test_eski_yeni_v2.csv + .sha256 (varsa üzerine yazılmaz).
Kullanım: python scripts/eski_yeni_test_v2.py
Testler: tests/test_eski_yeni_test_v2.py
"""
import hashlib
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

P = os.path.join(ROOT, "data", "processed")
CIKTI = os.path.join(P, "test_eski_yeni_v2.csv")
YENI = 6769
ESKILER = (551, 554, 556)
ESIK = 0.40
TEST_TURU = "eski_yeni_kanun_v2"
GORULEN_DOSYALAR = ["sentetik_modern_sade.csv", "sentetik_modern_sade_yedek_1258.csv", "sentetik_modern_sade_v3.csv",
                    "sentetik_modern_sade_v3_ek.csv", "egitim_gercek.csv", "egitim_gercek_v2.csv",
                    "dogrulama_gercek.csv", "test_gercek.csv", "test_modern_insan.csv", "kanun_paralel_ciftler.csv",
                    "test_modern_kaynak_v2.csv"]


def gorulen_cumleler() -> set:
    s = set()
    for f in GORULEN_DOSYALAR:
        yol = os.path.join(P, f)
        if os.path.exists(yol):
            d = pd.read_csv(yol, keep_default_na=False)
            for c in ("original", "simplified"):
                if c in d:
                    s |= set(d[c].astype(str).str.strip())
    return s


def test_kumesi(ciftler: pd.DataFrame, gorulen: set) -> pd.DataFrame:
    """Hizalanmış çiftlerden test: kaynak cümlede tekil, herhangi bir eğitim/test dosyasında geçen cümle (kaynak ya
    da hedef) atılır, sayı bayrakları eklenir."""
    from sade_filtreler import sayilar
    d = ciftler.assign(original=ciftler["original"].astype(str).str.strip(),
                       simplified=ciftler["simplified"].astype(str).str.strip())
    d = d[(d["original"] != "") & (d["simplified"] != "") & (d["original"] != d["simplified"])]
    d = d.drop_duplicates("original")
    d = d[~d["original"].isin(gorulen) & ~d["simplified"].isin(gorulen)]
    d = d[["original", "simplified", "source", "kanun_cifti"]].assign(test_turu=TEST_TURU).reset_index(drop=True)
    degismis = [sayilar(a) != sayilar(b) for a, b in zip(d["original"], d["simplified"])]
    return d.assign(sayi_degismis=degismis, eski_yeni_temiz=[not x for x in degismis])


def main() -> None:
    import kanun_paralel_veri_indir as k
    if os.path.exists(CIKTI):
        raise SystemExit(f"{CIKTI} zaten var; dondurulmuş test değiştirilmez.")
    yeni = k.maddelere_bol(k.hf_yeni_kanun(YENI))
    parcalar = []
    for no in ESKILER:
        metin = k.yerel_dosya(no)
        if not metin:
            raise SystemExit(f"data/external/kanunlar/{no}.txt yok.")
        c, _ = k.hizala(k.maddelere_bol(metin), yeni, ESIK)
        df = k.kalite_filtresi(pd.DataFrame(c), None)
        etiket = f"{no}-{YENI}"
        df = df.assign(kanun_cifti=etiket,
                       source=[f"Kanun {etiket} (md. {a} -> {b})" for a, b in zip(df["eski_madde"], df["yeni_madde"])])
        print(f"{etiket}: hizalanan {len(c)}, filtreden geçen {len(df)}")
        parcalar.append(df)
    test = test_kumesi(pd.concat(parcalar, ignore_index=True), gorulen_cumleler())
    test.to_csv(CIKTI, index=False)
    ozet = hashlib.sha256(open(CIKTI, "rb").read()).hexdigest()
    with open(CIKTI + ".sha256", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{ozet}  {os.path.basename(CIKTI)}\n")
    print(f"\n{len(test)} çift -> {CIKTI} (temiz {int(test['eski_yeni_temiz'].sum())})\nSHA-256: {ozet}")
    print(test["kanun_cifti"].value_counts().to_string())


if __name__ == "__main__":
    main()
