"""
İnsan test seti v2 için kaynak cümleleri seçer (spec S38, E4 öncesi). v1 (`test_modern_insan.csv`) E1-E3 kararlarında
üç kez kullanıldı; E4 kararı yalnız v2 ile verilir.

v1 ile aynı kural (modern_cumle_havuzu.test_kaynaklarini_sec): aynı 8 kanun, kanun başına 16 cümle, her cümle ayrı
maddeden, Ateşman'a göre tabakalı. Ek havuz 6 kanunun maddelerinin çoğunu kapsadığı için havuzda bulunmak
dışlama nedeni değildir; ölçüt, maddenin herhangi bir modelin eğitim ya da doğrulama verisine girmiş olmasıdır.
Aşağıdakilerin geçtiği maddelerin TAMAMI atlanır:
  - Tüm sentetik sürümler (sentetik_modern_sade.csv, _yedek_1258, _v3, _v3_ek): eğitim ve doğrulama
  - İnsan test v1 kaynakları (test_modern_kaynak.csv)
  - Eski→yeni çiftlerinin TÜM yeni kanun maddeleri (kanun_paralel_ciftler.csv): eğitimde bu cümleler hedef olarak
    görüldü (v1 yalnız test/doğrulama maddelerini dışlıyordu)
  - Few-shot maddeleri ve altın çiftlere benzeyen maddeler (aday_cumleler içinde)
Dış üretim adayı olup zincirde elenen ya da hiç üretilmeyen cümlelerin maddeleri kullanılabilir (hiçbir model görmedi).
Kullanılmamış maddesi 16'dan az olan kanunun payı, diğer kanunlara eşit dağıtılır (toplam kanun × 16 korunur).

Çıktı: data/processed/test_modern_kaynak_v2.csv (varsa üzerine yazılmaz).

İnceleme ve dondurma: taslaklar data/processed/test_modern_insan_v2_taslak.csv dosyasındadır. Kullanıcı her satırın
`karar` sütununa E (taslak doğru), D (`duzeltme` sütunundaki metin kullanılır) ya da H (satır testten çıkar) yazar.
`--dondur` boş karar bırakmaz, en az 100 kabul ister (S3), test_modern_insan_v2.csv ve SHA-256 özetini yazar.

Kullanım: python scripts/insan_test_v2.py [--kanun-basina 16 --seed 2026]
          python scripts/insan_test_v2.py --dondur
Testler: tests/test_insan_test_v2.py
"""
import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from modern_cumle_havuzu import (JSONL, KANUNLAR, aday_cumleler, benzerlik_anahtari,  # noqa: E402
                                 test_kaynaklarini_sec)

P = os.path.join(ROOT, "data", "processed")
CIKTI = os.path.join(P, "test_modern_kaynak_v2.csv")
TASLAK = os.path.join(P, "test_modern_insan_v2_taslak.csv")
TEST_V2 = os.path.join(P, "test_modern_insan_v2.csv")
EN_AZ_KABUL = 100
MADDE_DOSYALARI = ["sentetik_modern_sade.csv", "sentetik_modern_sade_yedek_1258.csv", "sentetik_modern_sade_v3.csv",
                   "sentetik_modern_sade_v3_ek.csv", "test_modern_kaynak.csv"]
CUMLE_DOSYALARI = ["sentetik_modern_sade.csv", "sentetik_modern_sade_yedek_1258.csv", "sentetik_modern_sade_v3.csv",
                   "sentetik_modern_sade_v3_ek.csv", "egitim_gercek.csv", "egitim_gercek_v2.csv", "dogrulama_gercek.csv",
                   "test_gercek.csv", "test_modern_insan.csv", "kanun_paralel_ciftler.csv"]


def haric_maddeler() -> set:
    haric = set()
    for f in MADDE_DOSYALARI:
        d = pd.read_csv(os.path.join(P, f), keep_default_na=False)
        haric |= {(int(k), int(m)) for k, m in zip(d["kanun"], d["madde"]) if str(k).isdigit() and str(m).isdigit()}
    par = pd.read_csv(os.path.join(P, "kanun_paralel_ciftler.csv"), keep_default_na=False)
    yeni_no = par["kanun_cifti"].astype(str).str.split("-").str[1].astype(int)
    haric |= set(zip(yeni_no, par["yeni_madde"].astype(int)))
    return haric


def gorulen_cumleler() -> set:
    s = set()
    for f in CUMLE_DOSYALARI:
        yol = os.path.join(P, f)
        if os.path.exists(yol):
            d = pd.read_csv(yol, keep_default_na=False)
            for c in ("original", "simplified"):
                if c in d:
                    s |= set(d[c].astype(str).str.strip())
    return s


def paylar(madde_sayisi: dict, toplam: int) -> dict:
    """Kanun başına pay: önce eşit, kullanılabilir madde sayısıyla sınırlı; açık kalan pay, sınıra takılmayan
    kanunlara sırayla birer birer dağıtılır."""
    pay = {k: 0 for k in madde_sayisi}
    kalan = toplam
    while kalan > 0:
        acik = [k for k in sorted(pay) if pay[k] < madde_sayisi[k]]
        if not acik:
            break
        for k in acik:
            if kalan == 0:
                break
            pay[k] += 1
            kalan -= 1
    return pay


def dondur(taslak_yolu: str, cikti: str, en_az: int = EN_AZ_KABUL) -> pd.DataFrame:
    """İncelenmiş taslaktan dondurulmuş insan testini yazar; SHA-256 özetini `cikti`.sha256 dosyasına koyar."""
    import hashlib
    if os.path.exists(cikti):
        raise SystemExit(f"{cikti} zaten var; dondurulmuş test değiştirilmez (değişirse adı v3 olur).")
    t = pd.read_csv(taslak_yolu, keep_default_na=False, encoding="utf-8-sig", dtype=str)
    karar = t["karar"].str.strip().str.upper()
    gecersiz = t.loc[~karar.isin(["E", "D", "H"]), "no"].tolist()
    if gecersiz:
        raise SystemExit(f"Kararı boş ya da geçersiz satırlar (E/D/H olmalı): {gecersiz}")
    bos_duzeltme = t.loc[karar.eq("D") & t["duzeltme"].str.strip().eq(""), "no"].tolist()
    if bos_duzeltme:
        raise SystemExit(f"D kararlı ama düzeltmesi boş satırlar: {bos_duzeltme}")
    t = t.assign(simplified=t["duzeltme"].where(karar.eq("D"), t["taslak"]).str.strip())[karar.ne("H")]
    if len(t) < en_az:
        raise SystemExit(f"Kabul edilen {len(t)} çift; en az {en_az} gerekli (S3).")
    out = t[["original", "simplified", "kanun", "madde", "zorluk"]].reset_index(drop=True)
    out.to_csv(cikti, index=False)
    ozet = hashlib.sha256(open(cikti, "rb").read()).hexdigest()
    with open(cikti + ".sha256", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{ozet}  {os.path.basename(cikti)}\n")
    print(f"{len(out)} çift -> {cikti}\nSHA-256: {ozet}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dondur", action="store_true", help="İncelenmiş taslaktan test_modern_insan_v2.csv yaz")
    ap.add_argument("--kanun-basina", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min-kelime", type=int, default=10)
    ap.add_argument("--max-kelime", type=int, default=70)
    args = ap.parse_args()
    if args.dondur:
        dondur(TASLAK, TEST_V2)
        return
    if os.path.exists(CIKTI):
        raise SystemExit(f"{CIKTI} zaten var; test kaynakları dondurulmuştur, yeniden seçilmez.")

    metinler = {}
    with open(JSONL, encoding="utf-8") as f:
        for satir in f:
            r = json.loads(satir)
            try:
                no = int(r.get("law_number"))
            except (TypeError, ValueError):
                continue
            if no in KANUNLAR:
                metinler[no] = r["text"]

    haric = haric_maddeler()
    print(f"Hariç tutulan madde: {len(haric)}")
    t = pd.read_csv(os.path.join(P, "test_gercek.csv"), keep_default_na=False)
    altin = [benzerlik_anahtari(s) for s in t.loc[t["test_turu"] == "altin_modern", "original"].astype(str)]
    df = aday_cumleler(metinler, haric, altin, args.min_kelime, args.max_kelime)
    gorulen = gorulen_cumleler()
    df = df[~df["original"].str.strip().isin(gorulen)]
    print(f"Görülmüş cümleler çıkarıldıktan sonra aday: {len(df)}")
    print(df.groupby("kanun").size().rename(index=KANUNLAR).to_string())

    madde_sayisi = df.groupby("kanun")["madde"].nunique().to_dict()
    pay = paylar(madde_sayisi, args.kanun_basina * len(KANUNLAR))
    print("Kullanılabilir madde:", madde_sayisi, "| pay:", pay)
    test = pd.concat([test_kaynaklarini_sec(df[df["kanun"] == k], p, args.seed + k) for k, p in pay.items() if p],
                     ignore_index=True)
    assert not set(zip(test["kanun"], test["madde"])) & haric
    test.to_csv(CIKTI, index=False)
    print(f"\n{len(test)} kaynak cümle -> {CIKTI}")
    print(pd.crosstab(test["kanun"], test["zorluk"]).rename(index=KANUNLAR).to_string())


if __name__ == "__main__":
    main()
