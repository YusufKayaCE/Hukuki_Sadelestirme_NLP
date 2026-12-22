"""E5'in son eğitimi için Drive'a kopyalanacak klasörü hazırlar: veri, uygulamanın kuralları, betik ve defter.

Girdi  : deney_v10 (3.081 eğitim, 300 modern doğrulama), ek_hedefler.csv, etiketsiz kanun cümleleri
Çıktı  : data/processed/e5_aday/e5_son/{E5_son.ipynb, egit.py, src/, veri/, manifest.json}
Kör test: test_modern_kaynak_v4.csv. Maddeleri hiçbir eğitim, doğrulama ya da havuz satırında yoktur.

Kullanım: python scripts/e5_son_paketle.py             (üretir; klasör varsa durur)
          python scripts/e5_son_paketle.py --denetle   (dosyalar değişmiş mi, sızıntı var mı)
"""
import argparse
import contextlib
import hashlib
import io
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK), str(KOK / "scripts")]
from korunan_testler import cakisma, korunan, maddeler  # noqa: E402
from src.sade_filtreler import kucuk  # noqa: E402

P = KOK / "data" / "processed"
V10 = P / "e5_aday" / "deney_v10"
EK = P / "e5_aday" / "e5_son_ek_hedefler.csv"
HEDEF = P / "e5_aday" / "e5_son"
KOR = P / "test_modern_kaynak_v4.csv"
KULLIYAT = KOK / "data" / "external" / "kanunlar" / "turkish_legislation_cleaned.jsonl"
KODLAR = ("__init__", "model", "nli", "metrics", "sade_filtreler", "anlam_koruma", "uretim_koruma", "son_koruma",
          "alternatif", "preprocessor", "dictionary_helper")
DRIVE = "e5_son"
TOHUM = 20261222
HAVUZ_BOYU = 9000
# Sekiz ana kanunun dışındaki güncel kanunlar: vergi, trafik, sosyal güvenlik, imar, icra, bankacılık, avukatlık...
DIGER = {5510, 2918, 4734, 6769, 3194, 2709, 5275, 5411, 6362, 2802, 3065, 5684, 5996, 6446, 4447, 5174, 5809, 5393, 2820,
         6458, 5362, 2863, 2547, 4458, 5018, 6284, 2004, 1136, 7201, 634, 5651, 6698, 4982, 5326, 2577, 3071, 2872, 4054,
         6331, 6356, 5395, 1512, 5490, 5188, 5199, 4208, 193, 213, 488, 492, 6183, 2942, 6306, 5403, 5846, 4735, 2886,
         4483, 3628, 5941, 6750, 6325, 5378, 2828, 5253, 5072, 2911, 2860, 3713, 6222, 5549, 7223, 6563}
_KARMASIK = re.compile(r"[;:]\s*[a-zçğı]\)|\(Ek|\(Değişik|\(Mülga|\d{2}/\d{2}/\d{4}.*\d{2}/\d{2}/\d{4}")


def oku(yol):
    return pd.read_csv(yol, keep_default_na=False, dtype=str, encoding="utf-8-sig")


def ozet(yol):
    # Satır sonu dönüşümü (git, Windows) içerik değişikliği sayılmaz.
    return hashlib.sha256(Path(yol).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def anahtar(df):
    return list(zip(df.kanun.astype(int), df.madde.astype(int)))


def disla(df, kume):
    return df[[k not in kume for k in anahtar(df)]]


def aday_havuzu():
    """Eğitimde kullanılmamış, korunan testlerle çakışmayan kanun cümleleri."""
    from modern_cumle_havuzu import KANUNLAR, aday_cumleler
    ana = pd.concat([oku(P / "modern_cumle_havuzu.csv"), oku(P / "modern_cumle_havuzu_ek.csv")]).assign(tur="ana")
    metinler = {}
    with KULLIYAT.open(encoding="utf8") as f:
        for satir in f:
            r = json.loads(satir)
            no = int(r["law_number"]) if str(r["law_number"]).isdigit() else 0
            if no in DIGER and no not in KANUNLAR and r["text"]:
                metinler[no] = r["text"]
    with contextlib.redirect_stdout(io.StringIO()):
        diger = aday_cumleler(metinler, set(), [], 10, 60).assign(tur="diger")
    df = pd.concat([ana, diger[~diger.original.str.contains(_KARMASIK)]]).astype(str)
    return df.drop_duplicates("original").reset_index(drop=True)


def _kokler(s):
    return {w[:5] for w in re.findall(r"\w+", kucuk(s)) if len(w) > 3}


class Yakin:
    """Sözcük kökleri büyük ölçüde aynı olan cümleleri bulur."""

    def __init__(self, metinler):
        self.kume, self.ters = [], defaultdict(set)
        for m in metinler:
            self.ekle(m)

    def ekle(self, m):
        a = _kokler(m)
        for w in a:
            self.ters[w].add(len(self.kume))
        self.kume.append(a)

    def var(self, m, esik=.6):
        a, say = _kokler(m), defaultdict(int)
        for w in a:
            for i in self.ters[w]:
                say[i] += 1
        return any(n / len(a | self.kume[i]) >= esik for i, n in say.items() if n >= esik * len(a))


def kor_test_sec(aday, kullanilan):
    """Ana kanunlardan 80, diğerlerinden 80 cümle; madde başına en çok bir, kanun başına sınırlı."""
    rng, secilen = random.Random(TOHUM), []
    yakin = Yakin(kullanilan)
    for tur, ust in (("ana", 16), ("diger", 2)):
        alt = aday[(aday.tur == tur) & aday.kelime.astype(int).between(12, 45)]
        sira, kanun, madde, n = list(alt.index), defaultdict(int), set(), 0
        rng.shuffle(sira)
        for i in sira:
            k, m = alt.kanun[i], alt.madde[i]
            if n == 80:
                break
            if kanun[k] >= ust or (k, m) in madde or yakin.var(alt.original[i]):
                continue
            kanun[k] += 1
            madde.add((k, m))
            yakin.ekle(alt.original[i])
            secilen.append(i)
            n += 1
    return aday.loc[secilen, ["original", "kanun", "madde", "kelime", "atesman", "tur"]]


def defter():
    kod = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.splitlines(True))
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(
        accelerator="GPU", colab=dict(gpuType="A100"), kernelspec=dict(name="python3", display_name="Python 3")), cells=[
        dict(cell_type="markdown", metadata={}, source=(
            "# E5 son eğitim\n"
            "Çalışma zamanı türünü **A100 GPU** seçin, sonra **Çalışma zamanı > Tümünü çalıştır** deyin. Başka işlem gerekmez.\n\n"
            "Bağlantı koparsa yeniden **Tümünü çalıştır** deyin. Biten denemeler tekrarlanmaz.\n\n"
            "Son satırda `KAYDEDİLDİ` yazınca model Drive'da `hukuki_sadelestirme/hukuki_model_e5_son` klasöründedir. "
            "E3 ve önceki E5 değişmez.\n\n"
            "Temel model `vngrs/VBART-Large-Base` (CC BY-NC-SA 4.0): yalnız ticari olmayan kullanım.").splitlines(True)),
        kod(f"""from google.colab import drive
drive.mount("/content/drive")
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
D = Path("/content/drive/MyDrive/hukuki_sadelestirme")
K, C = D / "{DRIVE}", Path("/content/e5_son")
shutil.rmtree(C, ignore_errors=True)
shutil.copytree(K, C, ignore=shutil.ignore_patterns("calisma"))
for ad, beklenen in json.loads((C / "manifest.json").read_text(encoding="utf8")).items():
    if hashlib.sha256((C / ad).read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest() != beklenen:
        raise ValueError(f"Eksik ya da değişmiş dosya: {{ad}}")
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Çalışma zamanı > Çalışma zamanı türünü değiştir > A100 GPU seçin")
print(torch.cuda.get_device_name(0), "| dosyalar tam")"""),
        kod("""%pip install -q "transformers==5.19.0" onnxruntime
from huggingface_hub import hf_hub_download
sys.path.insert(0, str(C))
from src.nli import REV
for ad in ("tokenizer.json", "onnx/model_quantized.onnx"):
    yol = hf_hub_download("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", ad, revision=REV)
    hedef = Path("/content/nli") / Path(ad).name
    hedef.parent.mkdir(exist_ok=True)
    shutil.copy(yol, hedef)
print("Anlam karşılaştırma modeli hazır")"""),
        kod("""!cd /content/e5_son && python -u egit.py --cikti /content/calisma --yedek "{K}/calisma" --hedef "{D}/hukuki_model_e5_son" --nli /content/nli --hizlar 4e-5 8e-5 --tur 10 --havuz 6000"""),
    ])


def uret(hedef=HEDEF, kor=KOR):
    if hedef.exists():
        raise FileExistsError(f"{hedef} zaten var. Üzerine yazılmaz; önce kendiniz taşıyın.")
    eg, dg, ek = oku(V10 / "egitim.csv"), oku(V10 / "dogrulama.csv"), oku(EK)
    dg = dg[dg.kaynak_turu == "val_modern"]
    aday = aday_havuzu()
    aday = aday[~cakisma(aday, korunan())]
    aday = disla(aday[~aday.original.isin(set(eg.original) | set(dg.original) | set(ek.original))], maddeler(dg))
    # Kör test donduruldu. 22 Aralık 2026'da kor_test_sec ile 160 cümle seçildi; E3'ün eski eğitim dosyalarında
    # maddesi geçen 23'ü çıkarıldı. İlk paketin havuzu 160 cümlenin hepsini dışlar.
    test = oku(kor)
    aday = disla(aday, set(anahtar(test)))
    yakin = Yakin([*dg.original, *test.original])
    aday = aday[[not yakin.var(x) for x in aday.original]]
    # Ana kanunların tamamı, kalan yer diğer kanunlardan
    ana = aday[aday.tur == "ana"]
    diger = aday[aday.tur == "diger"].sample(HAVUZ_BOYU - len(ana), random_state=TOHUM)
    havuz = pd.concat([ana, diger]).sample(frac=1, random_state=TOHUM)[["original", "kanun", "madde"]]
    egitim = pd.concat([eg[["original", "simplified", "kanun", "madde"]].assign(kaynak="v10"),
                        ek[["original", "simplified", "kanun", "madde"]].assign(kaynak="son_ek")])
    (hedef / "veri").mkdir(parents=True)
    (hedef / "src").mkdir()
    egitim.to_csv(hedef / "veri" / "egitim.csv", index=False, encoding="utf-8")
    dg[["original", "simplified", "kanun"]].to_csv(hedef / "veri" / "dogrulama.csv", index=False, encoding="utf-8")
    havuz.to_csv(hedef / "veri" / "havuz.csv", index=False, encoding="utf-8")
    for ad in KODLAR:
        shutil.copy(KOK / "src" / f"{ad}.py", hedef / "src")
    shutil.copy(KOK / "scripts" / "e5_son_egit.py", hedef / "egit.py")
    (hedef / "E5_son.ipynb").write_text(json.dumps(defter(), ensure_ascii=False, indent=1), encoding="utf8")
    dosyalar = sorted(f for f in hedef.rglob("*") if f.is_file() and f.suffix != ".ipynb")
    (hedef / "manifest.json").write_text(json.dumps({f.relative_to(hedef).as_posix(): ozet(f) for f in dosyalar}, indent=1),
                                         encoding="utf8")
    return denetle(hedef, kor)


def denetle(hedef=HEDEF, kor=KOR):
    """Sorunların listesi. Boşsa paket tamdır."""
    sorun = [f"değişmiş ya da eksik: {ad}" for ad, o in json.loads((hedef / "manifest.json").read_text("utf8")).items()
             if not (hedef / ad).is_file() or ozet(hedef / ad) != o]
    # Eğitim 22 Aralık 2026'daki model.py ile başladı. Sonradan yalnız uygulamanın aday seçimi değişti.
    sorun += [f"projedeki kod yeni: {ad}" for ad in KODLAR if ad != "model" and ozet(KOK / "src" / f"{ad}.py") != ozet(hedef / "src" / f"{ad}.py")]
    if ozet(KOK / "scripts" / "e5_son_egit.py") != ozet(hedef / "egit.py"):
        sorun.append("projedeki eğitim betiği yeni")
    eg, dg, hv, test = (oku(y) for y in (hedef / "veri" / "egitim.csv", hedef / "veri" / "dogrulama.csv",
                                         hedef / "veri" / "havuz.csv", kor))
    if len(dg) != 300 or eg.original.duplicated().any() or hv.original.duplicated().any():
        sorun.append("satır sayısı ya da tekrar")
    if set(eg.original) & set(dg.original) or set(hv.original) & (set(eg.original) | set(dg.original)):
        sorun.append("eğitim, doğrulama ve havuz ayrık değil")
    for ad, df in (("eğitim", eg), ("havuz", hv)):
        n = int(cakisma(df, [*korunan(), test]).sum())
        if n:
            sorun.append(f"{ad}: korunan testle çakışan {n} satır")
    return sorun


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--denetle", action="store_true")
    sonuc = denetle() if ap.parse_args().denetle else uret()
    print("\n".join(sonuc) or "Paket tam.")
    for ad in ("egitim", "dogrulama", "havuz"):
        print(ad, len(oku(HEDEF / "veri" / f"{ad}.csv")))
    print("kör test", len(oku(KOR)))
    sys.exit(bool(sonuc))
