"""Zincirden geçen dış üretim çiftlerini mT5 eğitim dosyasına (sentetik_modern_sade.csv) dönüştürür (spec S38).

- Girdi: data/processed/harici/harici_zincir.csv (kabul=True satırlar; scripts/harici_zincir.py).
- Doğrulama: yeni çiftlerin ~%10'u, en az 300 çift (spec S8 `val_modern`), madde düzeyinde (aynı kanun+madde hep
  aynı kümede) `dogrulama`.
- Test güvencesi: test_modern_insan / test_gercek ile aynı kaynak cümle ya da insan testindeki madde atılır.
- --taban: isteğe bağlı eski sentetik dosya. Kümesi korunur; yinelenen kaynak cümlede dış üretim çifti tutulur;
  tabanda geçen bir maddenin yeni çiftleri tabanın kümesini alır (madde sızıntısı olmasın).
  Not: sentetik_modern_sade_v3_ek.csv kalite denetiminden kaldı (%8,5 hata, S19 eşiği %5); varsayılan taban yok.
- Mevcut sentetik_modern_sade.csv üzerine yazılmadan önce bir kez yedeklenir (yedek varsa yedeğe dokunulmaz).
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from sade_filtreler import atesman, kopya_orani

KOK = Path(__file__).resolve().parent.parent
P = KOK / "data" / "processed"
SUTUNLAR = ["original", "simplified", "source", "kaynak_turu", "kume", "kanun", "madde", "atesman_kazanc",
            "kopya_orani"]


def madde_anahtari(df):
    return df["kanun"].astype(str).str.strip() + "/" + df["madde"].astype(str).str.strip()


def yeni_ciftler(zincir):
    k = zincir[zincir["kabul"].astype(str).eq("True")].copy()
    k["original"] = k["original"].str.strip()
    k["simplified"] = k["simplified"].str.strip()
    k["source"] = "harici_v2"
    k["kaynak_turu"] = "sentetik_modern"
    k["atesman_kazanc"] = [atesman(s) - atesman(o) for o, s in zip(k["original"], k["simplified"])]
    k["kopya_orani"] = [kopya_orani(o, s) for o, s in zip(k["original"], k["simplified"])]
    k["kume"] = ""
    return k


def test_disi(df, testler):
    cumleler = set()
    maddeler = set()
    for t in testler:
        cumleler |= set(t["original"].astype(str).str.strip())
        if {"kanun", "madde"} <= set(t.columns):
            maddeler |= set(madde_anahtari(t))
    at = df["original"].isin(cumleler) | madde_anahtari(df).isin(maddeler)
    return df[~at], int(at.sum())


def kume_ata(yeni, taban=None, oran=0.10, seed=42, en_az=300):
    """Yeni çiftlere madde düzeyinde kume verir. Tabanda geçen madde tabanın kümesini alır."""
    yeni = yeni.copy()
    anahtar = madde_anahtari(yeni)
    if taban is not None and len(taban):
        tk = taban.assign(_m=madde_anahtari(taban)).groupby("_m")["kume"].agg(
            lambda s: "dogrulama" if s.eq("dogrulama").any() else "egitim")
        yeni["kume"] = anahtar.map(tk).fillna("")
    serbest = anahtar[yeni["kume"].eq("")]
    maddeler = serbest.drop_duplicates().to_numpy()
    np.random.default_rng(seed).shuffle(maddeler)
    boy = serbest.value_counts()
    hedef = max(round(oran * len(yeni)), en_az) - int(yeni["kume"].eq("dogrulama").sum())
    dogrulama, say = set(), 0
    for m in maddeler:
        if say >= hedef:
            break
        dogrulama.add(m)
        say += int(boy[m])
    bos = yeni["kume"].eq("")
    yeni.loc[bos, "kume"] = np.where(anahtar[bos].isin(dogrulama), "dogrulama", "egitim")
    return yeni


def birlestir(zincir, testler, taban=None, oran=0.10, seed=42, en_az=300):
    yeni, test_atilan = test_disi(yeni_ciftler(zincir), testler)
    rapor = dict(yeni_kabul=int(zincir["kabul"].astype(str).eq("True").sum()), test_atilan=test_atilan)
    if taban is not None:
        taban = taban.copy()
        taban["original"] = taban["original"].str.strip()
        taban, rapor["taban_test_atilan"] = test_disi(taban, testler)
        ayni = taban["original"].isin(set(yeni["original"]))
        rapor["taban_yinelenen_atilan"] = int(ayni.sum())
        taban = taban[~ayni]
    yeni = kume_ata(yeni, taban, oran, seed, en_az)
    son = pd.concat([taban[SUTUNLAR], yeni[SUTUNLAR]] if taban is not None else [yeni[SUTUNLAR]],
                    ignore_index=True)
    son = son.drop_duplicates(subset=["original"], keep="last").reset_index(drop=True)
    m = madde_anahtari(son)
    assert not (m[son["kume"].eq("egitim")].isin(set(m[son["kume"].eq("dogrulama")]))).any(), "madde sızıntısı"
    return son, rapor


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--taban", default=None, help="eski sentetik dosya adı (data/processed altında); varsayılan yok")
    ap.add_argument("--dogrulama-orani", type=float, default=0.10)
    ap.add_argument("--en-az-dogrulama", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cikti", default="sentetik_modern_sade.csv")
    a = ap.parse_args()
    zincir = pd.read_csv(P / "harici" / "harici_zincir.csv", keep_default_na=False)
    testler = [pd.read_csv(P / f, keep_default_na=False) for f in ("test_modern_insan.csv", "test_gercek.csv")]
    taban = pd.read_csv(P / a.taban, keep_default_na=False) if a.taban else None
    son, rapor = birlestir(zincir, testler, taban, a.dogrulama_orani, a.seed, a.en_az_dogrulama)
    cikti = P / a.cikti
    if cikti.exists():
        yedek = cikti.with_name(f"{cikti.stem}_yedek_{len(pd.read_csv(cikti))}.csv")
        if not yedek.exists():
            shutil.copy2(cikti, yedek)
            print(f"Yedeklendi: {yedek.relative_to(KOK)}")
    son.to_csv(cikti, index=False)
    print(f"Yazıldı: {cikti.relative_to(KOK)}  {len(son)} çift  {son['kume'].value_counts().to_dict()}")
    print(f"  kaynak: {son['source'].value_counts().to_dict()}")
    print(f"  {rapor}")
    print(f"  madde: eğitim {madde_anahtari(son[son['kume'] == 'egitim']).nunique()}, "
          f"doğrulama {madde_anahtari(son[son['kume'] == 'dogrulama']).nunique()}")


if __name__ == "__main__":
    main()
