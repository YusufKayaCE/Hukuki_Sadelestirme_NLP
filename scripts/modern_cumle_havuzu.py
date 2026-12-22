"""
Sentetik veri üretimi (4. tur) için GERÇEK modern kanun cümlelerinden bir havuz hazırlar.
Bu cümleler Colab'da açık bir LLM'e verilip sade Türkçeye çevrilecek
(notebooks/colab_sentetik_veri_uret.ipynb). Kaynak cümleler gerçek kanun metnidir; yalnızca hedefler sentetiktir.

Kaynak: data/external/kanunlar/turkish_legislation_cleaned.jsonl
        (Hugging Face hasankursun/turkish-legislation-corpus, CC BY 4.0; kanun_paralel_veri_indir.py indirir)

Sızıntıyı önlemek için çıkarılanlar:
  - Test ve doğrulama kümesindeki eski→yeni çiftlerin YENİ kanun maddelerinin tamamı
  - 17 altın çiftin geldiği maddelerin tamamı (altın kaynak cümlelerine benzeyen cümle içeren her madde)
  - Few-shot örneklerinin geldiği maddelerin tamamı (scripts/sade_ornekler.py: FEW_SHOT_MADDELERI)
  - İnsan test setinin kaynak maddelerinin tamamı (aşağıda)
  - Ek/geçici maddeler, mülga maddeler, değişiklik notları

Temizlik: Dipnot ("[96]") ve birleşik fıkra ("... verilir. (2) Ancak ...") kalıntıları cümleyi böler
(kalintilardan_ayir); mülga "(…)" içeren ve cümle ortasından başlayan parçalar atılır.
Testler: tests/test_modern_cumle_havuzu.py

İnsan test seti (spec S18): havuz örneklenmeden ÖNCE, her kanundan ayrı maddelerden ~16 cümle
(toplam ~130) Ateşman'a göre tabakalı seçilir ve bu maddeler havuzdan tamamen çıkarılır.
data/processed/test_modern_kaynak.csv zaten varsa aynen korunur (--testi-yenile ile yeniden seçilir),
böylece havuz yeniden üretilse bile test kaynakları değişmez.

Çıktılar:
  - data/processed/modern_cumle_havuzu.csv  (original, kanun, madde, kelime, atesman)
  - data/processed/test_modern_kaynak.csv   (original, kanun, madde, kelime, atesman, zorluk)
  - data/processed/modern_cumle_havuzu_ek.csv (yalnız --ek-kanun-basina ile; mevcut havuz değişmez)
Kullanım: python scripts/modern_cumle_havuzu.py [--en-fazla 5000 --test-kanun-basina 16]
          python scripts/modern_cumle_havuzu.py --ek-kanun-basina 1250
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from kanun_paralel_veri_indir import maddelere_bol, cumlelere_bol, cumle_temizle  # noqa: E402
from guvenli_yaz import YARDIM, csv_yaz  # noqa: E402
from korunan_testler import korunan, maddeler as korunan_maddeler  # noqa: E402
from sade_filtreler import atesman, kucuk  # noqa: E402
from sade_ornekler import FEW_SHOT_MADDELERI  # noqa: E402

JSONL = os.path.join(ROOT, "data", "external", "kanunlar", "turkish_legislation_cleaned.jsonl")
PARALEL = os.path.join(ROOT, "data", "processed", "kanun_paralel_ciftler.csv")
TEST = os.path.join(ROOT, "data", "processed", "test_gercek.csv")
DOGRULAMA = os.path.join(ROOT, "data", "processed", "dogrulama_gercek.csv")
CIKTI = os.path.join(ROOT, "data", "processed", "modern_cumle_havuzu.csv")
TEST_KAYNAK = os.path.join(ROOT, "data", "processed", "test_modern_kaynak.csv")
EK_CIKTI = os.path.join(ROOT, "data", "processed", "modern_cumle_havuzu_ek.csv")

# Uygulamanın asıl hedefi olan, günlük hayata dokunan güncel kanunlar
KANUNLAR = {
    4721: "Türk Medeni Kanunu",
    6098: "Türk Borçlar Kanunu",
    6100: "Hukuk Muhakemeleri Kanunu",
    5237: "Türk Ceza Kanunu",
    5271: "Ceza Muhakemesi Kanunu",
    6102: "Türk Ticaret Kanunu",
    4857: "İş Kanunu",
    6502: "Tüketicinin Korunması Hakkında Kanun",
}

def test_kaynaklarini_sec(df: pd.DataFrame, kanun_basina: int, seed: int) -> pd.DataFrame:
    """Her kanundan, her biri AYRI maddeden gelen `kanun_basina` cümle; Ateşman üçte birlik dilimlerine
    (zor/orta/kolay) eşit dağıtılır. Kalan pay rastgele dilimlerden tamamlanır."""
    rng = np.random.default_rng(seed)
    secilen = []
    for no, g in df.groupby("kanun"):
        g = g.assign(zorluk=pd.qcut(g["atesman"].rank(method="first"), 3, labels=["zor", "orta", "kolay"]))
        g = g.sample(frac=1.0, random_state=int(rng.integers(1e9))).drop_duplicates("madde")  # madde başına 1 cümle
        pay = [kanun_basina // 3 + (i < kanun_basina % 3) for i in range(3)]
        parca = [g[g["zorluk"] == z].head(p) for z, p in zip(["zor", "orta", "kolay"], pay)]
        kalan = kanun_basina - sum(len(p) for p in parca)
        if kalan:
            parca.append(g.drop(pd.concat(parca).index).head(kalan))
        secilen.append(pd.concat(parca))
    return pd.concat(secilen).reset_index(drop=True)


# Külliyatta cümleye yapışmış dipnot numarası ("[96]") ve arkasından gelen fıkra numarası ("(2)"), ya da
# nokta/iki nokta sonrası yeni fıkra numarası. Bunlar iki ayrı cümleyi tek cümle gibi birleştiriyor.
_KALINTI = re.compile(r"\s*\[\d+\]\s*(?:\(\d+\)\s*)?|(?<=[.:;])\s+\(\d+\)\s+")
_MULGA = ("(…)", "(...)")


def kalintilardan_ayir(cumle: str) -> list:
    """Dipnot/fıkra kalıntısında cümleyi böler. Mülga metin "(…)" içeren parçalar ve bölmeden sonra
    cümle ortasından (küçük harf ya da rakamla) başlayan yarım parçalar atılır."""
    parcalar = [p.strip() for p in _KALINTI.split(cumle) if p and p.strip()]
    return [p for i, p in enumerate(parcalar)
            if not any(m in p for m in _MULGA) and (i == 0 or p[0].isupper())]


_SAYIM_SONU = re.compile(r"(?:^|[\s,])\d+\.$")          # "... kurulması, 3." (sonraki bendin numarası)
_ROMEN_BENT = re.compile(r"^[IVXL]+\s*[-.)]\s")         # "IV- İşçinin ... aşması." (sayım bendi, hüküm değil)


def kesik_kaynak(cumle: str) -> bool:
    """Bent/sayım parçası: tam hüküm cümlesi değil. Aşama 1 denetiminde üretici bunlara hüküm uydurdu
    ("3. maddede açıklanmıştır") ya da bendi olgu iddiasına çevirdi."""
    c = cumle.strip()
    return bool(_SAYIM_SONU.search(c) or _ROMEN_BENT.match(c))


def zor_oncelikli_sec(g: pd.DataFrame, pay: int, rng) -> pd.DataFrame:
    """Bir kanunun cümlelerinden `pay` kadar: %70'i en düşük Ateşman'lı (zor), kalanı rastgele."""
    g = g.sort_values("atesman")
    zor = g.head(int(pay * 0.7))
    kalan = g.drop(zor.index)
    rastgele = kalan.sample(n=min(len(kalan), pay - len(zor)), random_state=int(rng.integers(1e9)))
    return pd.concat([zor, rastgele])


def ek_havuz_sec(aday: pd.DataFrame, mevcut: pd.DataFrame, kanun_basina_toplam: int, seed: int) -> pd.DataFrame:
    """Mevcut havuzda olmayan aday cümlelerden ek havuz. Her kanunda mevcut + ek toplamı
    `kanun_basina_toplam`'ı geçmez; seçim mevcut havuzla aynı kuralla (zor öncelikli) yapılır."""
    rng = np.random.default_rng(seed)
    kalan = aday[~aday["original"].isin(set(mevcut["original"]))]
    mevcut_say = mevcut.groupby("kanun").size()
    secilen = []
    for no, g in kalan.groupby("kanun"):
        pay = max(0, kanun_basina_toplam - int(mevcut_say.get(no, 0)))
        if pay:
            secilen.append(zor_oncelikli_sec(g, pay, rng))
    if not secilen:
        return aday.head(0)
    return pd.concat(secilen).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def benzerlik_anahtari(s: str) -> set:
    return {w[:6] for w in re.findall(r"\w+", kucuk(s)) if len(w) >= 4}


def aday_cumleler(metinler: dict, haric: set, altin: list, min_kelime: int, max_kelime: int) -> pd.DataFrame:
    """Kanun metinlerinden aday kaynak cümleler (original, kanun, madde, kelime, atesman). `haric` ve few-shot
    maddeleri ile altın çift kaynaklarına benzeyen maddeler atlanır. insan_test_v2.py de kullanır."""
    satirlar, altin_haric, kalinti_bolunen = [], set(), 0
    for no, metin in metinler.items():
        for madde, govde in maddelere_bol(metin).items():
            if (no, madde) in haric or (no, madde) in FEW_SHOT_MADDELERI:
                continue
            anahtar = benzerlik_anahtari(govde)
            if any(len(a & anahtar) / max(1, len(a)) >= 0.6 for a in altin):
                altin_haric.add((no, madde))
                continue
            for ham_cumle in cumlelere_bol(govde):
                ham_cumle = re.sub(r"^\s*\(\d+\)\s*", "", cumle_temizle(ham_cumle)).strip()
                parcalar = kalintilardan_ayir(ham_cumle)
                kalinti_bolunen += len(parcalar) != 1 or parcalar[0] != ham_cumle
                for c in parcalar:
                    n = len(c.split())
                    if not (min_kelime <= n <= max_kelime) or not c.endswith(".") or kesik_kaynak(c):
                        continue
                    if re.search(r"\b(?:yürürlüğe girer|yürütür|ilgili kanunlara işlenmiştir|yönetmelik\w*|yürürlük tarihinden)", c, re.I):
                        continue
                    satirlar.append({"original": c, "kanun": no, "madde": madde, "kelime": n,
                                     "atesman": round(atesman(c), 1)})
    print(f"Altın çiftler nedeniyle hariç tutulan madde: {len(altin_haric)} {sorted(altin_haric)}")
    print(f"Dipnot/fıkra kalıntısı nedeniyle bölünen ya da atılan ham cümle: {kalinti_bolunen}")

    df = pd.DataFrame(satirlar).drop_duplicates("original")
    kalan_kalinti = df["original"].str.contains(r"\[\d+\]|(?<=[.:;])\s\(\d+\)\s", regex=True)
    if kalan_kalinti.any():   # güvence: ayırıcının kaçırdığı biçim olursa cümle havuza/teste girmez
        print(f"Uyarı: ayrılamayan {int(kalan_kalinti.sum())} kalıntılı cümle atıldı, ör.: {df.loc[kalan_kalinti, 'original'].iloc[0][:120]}")
        df = df[~kalan_kalinti]
    print(f"Aday cümle: {len(df)}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--en-fazla", type=int, default=5000, help="Havuzdaki en fazla cümle sayısı")
    ap.add_argument("--min-kelime", type=int, default=10)
    ap.add_argument("--max-kelime", type=int, default=70)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-kanun-basina", type=int, default=16,
                    help="İnsan test seti için her kanundan ayrılan kaynak cümle sayısı (8 kanun x 16 ≈ 130)")
    ap.add_argument("--testi-yenile", action="store_true",
                    help="Var olan test_modern_kaynak.csv'yi korumak yerine test kaynaklarını yeniden seç")
    ap.add_argument("--ek-kanun-basina", type=int, default=0,
                    help="Mevcut havuza dokunmadan ek havuz üret: her kanunda mevcut + ek en fazla bu kadar "
                         "(ör. 1250). Çıktı: modern_cumle_havuzu_ek.csv")
    ap.add_argument("--yenile", action="store_true", help=YARDIM)
    args = ap.parse_args()

    if not os.path.exists(JSONL):
        raise SystemExit(f"{JSONL} yok. Önce: python scripts/kanun_paralel_veri_indir.py")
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
    eksik = set(KANUNLAR) - set(metinler)
    if eksik:
        print("Uyarı: külliyatta bulunamayan kanunlar:", sorted(eksik))

    # 1) Test/doğrulama çiftlerinin yeni kanun maddeleri
    haric = set()
    if os.path.exists(PARALEL):
        par = pd.read_csv(PARALEL)
        par["yeni_no"] = par["kanun_cifti"].astype(str).str.split("-").str[1].astype(int)
        korunan = set()
        for yol in (TEST, DOGRULAMA):
            if os.path.exists(yol):
                korunan |= set(pd.read_csv(yol)["original"].astype(str).str.strip())
        for _, r in par[par["original"].astype(str).str.strip().isin(korunan)].iterrows():
            haric.add((int(r["yeni_no"]), int(r["yeni_madde"])))
    print(f"Test/doğrulama nedeniyle hariç tutulan yeni kanun maddesi: {len(haric)}")

    # 2) Altın çiftlerin kaynak cümleleri (madde bazında hariç tutulacak)
    altin = []
    if os.path.exists(TEST):
        t = pd.read_csv(TEST)
        if "test_turu" in t:
            altin = [benzerlik_anahtari(s) for s in t.loc[t["test_turu"] == "altin_modern", "original"].astype(str)]

    df = aday_cumleler(metinler, haric, altin, args.min_kelime, args.max_kelime)

    # İnsan test seti kaynakları: havuz örneklenmeden önce ayrılır, maddeleri havuzdan tamamen çıkar
    if os.path.exists(TEST_KAYNAK) and not args.testi_yenile:
        test = pd.read_csv(TEST_KAYNAK)
        print(f"Var olan test kaynakları korundu: {len(test)} cümle ({TEST_KAYNAK})")
    else:
        test = test_kaynaklarini_sec(df, args.test_kanun_basina, args.seed)
        csv_yaz(test, TEST_KAYNAK, args.testi_yenile)
        print(f"Test kaynakları seçildi: {len(test)} cümle -> {TEST_KAYNAK}")
        print(pd.crosstab(test["kanun"], test["zorluk"]).to_string())
    test_maddeleri = set(zip(test["kanun"].astype(int), test["madde"].astype(int)))
    if test_maddeleri & FEW_SHOT_MADDELERI:
        raise SystemExit(f"Test kaynakları few-shot maddeleriyle çakışıyor: {test_maddeleri & FEW_SHOT_MADDELERI}")
    # Bu komutun ayırdığı testin yanında, sonradan eklenen bütün korunan testler de havuzdan çıkar
    korunan_cumleler = set()
    for t in korunan():
        test_maddeleri |= korunan_maddeler(t)
        korunan_cumleler |= set(t["original"].astype(str).str.strip())
    df = df[[(k, m) not in test_maddeleri for k, m in zip(df["kanun"], df["madde"])]
            & ~df["original"].str.strip().isin(korunan_cumleler)]
    print(f"Test maddeleri çıkarıldıktan sonra aday cümle: {len(df)}")

    if args.ek_kanun_basina:
        # Ek havuz: mevcut havuz AYNEN kalır (Colab'daki üretim parçaları satır sırasına bağlı)
        mevcut = pd.read_csv(CIKTI)
        ek = ek_havuz_sec(df, mevcut, args.ek_kanun_basina, args.seed)
        ek_maddeleri = set(zip(ek["kanun"], ek["madde"]))
        if ek_maddeleri & (test_maddeleri | FEW_SHOT_MADDELERI):
            raise SystemExit("Ek havuz, test ya da few-shot maddeleriyle çakışıyor!")
        if set(ek["original"]) & set(mevcut["original"]):
            raise SystemExit("Ek havuz mevcut havuzla çakışıyor!")
        csv_yaz(ek, EK_CIKTI, args.yenile)
        print(f"\nEk havuz: {len(ek)} cümle -> {EK_CIKTI} (mevcut havuz {len(mevcut)} cümle, değişmedi)")
        print(pd.DataFrame({"mevcut": mevcut.groupby("kanun").size(), "ek": ek.groupby("kanun").size()})
              .fillna(0).astype(int).rename(index=KANUNLAR).to_string())
        print(f"Ortalama kelime: {ek['kelime'].mean():.1f} | ortalama Ateşman: {ek['atesman'].mean():.1f}")
        return

    # Zor (Ateşman'ı düşük) cümlelere öncelik; kanunlar arasında dengeli
    pay = max(1, args.en_fazla // max(1, df["kanun"].nunique()))
    rng = np.random.default_rng(args.seed)
    secilen = [zor_oncelikli_sec(g, pay, rng) for _, g in df.groupby("kanun")]
    havuz = pd.concat(secilen).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    havuz_maddeleri = set(zip(havuz["kanun"], havuz["madde"]))
    if havuz_maddeleri & (test_maddeleri | FEW_SHOT_MADDELERI):
        raise SystemExit("Havuz, test ya da few-shot maddeleriyle çakışıyor!")
    csv_yaz(havuz, CIKTI, args.yenile)
    print(f"\nHavuz: {len(havuz)} cümle -> {CIKTI}")
    print(havuz["kanun"].map(KANUNLAR).value_counts().to_string())
    print(f"Ortalama kelime: {havuz['kelime'].mean():.1f} | ortalama Ateşman: {havuz['atesman'].mean():.1f}")


if __name__ == "__main__":
    main()
