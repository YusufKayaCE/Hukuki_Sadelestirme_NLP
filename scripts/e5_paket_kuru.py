"""E5 paketi için yerel duman testi. Ayrı eğitim ortamında çalıştırılır, indirme ve eğitim yapmaz."""
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

if __package__:
    from . import e5_paketle as paket
else:
    import e5_paketle as paket


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", USE_TF="0", TOKENIZERS_PARALLELISM="false")
    import numpy as np
    import pandas as pd

    fark = paket.eskimis(paket.HEDEF)
    if fark:
        raise SystemExit(f"Paket güncel değil {fark}")
    with tempfile.TemporaryDirectory() as tmp:
        # Yalnız yerel koddan yeniden üretilen defterle aynı içeriği çalıştır.
        yeni = Path(tmp) / "deney"
        paket.uret(yeni)
        if paket.oku(yeni / "E5_deney.zip") != paket.oku(paket.HEDEF / "E5_deney.zip"):
            raise SystemExit("Yeniden üretilen paket ile kayıtlı paket farklı.")
        with ZipFile(yeni / "E5_deney.zip") as z:
            for ad in z.namelist():
                if ad.startswith("e5_veri/"):
                    z.extract(ad, tmp)
            hucreler = json.loads(z.read("E5_deney.ipynb"))["cells"]

        veri = Path(tmp) / "e5_veri"
        sys.path.insert(0, str(veri))
        try:
            import e5_secim
            from sade_filtreler import sayilar, olumsuz
            # Drive hücresinin yalnız ölçümde gereken yerel ayarları.
            ayar = dict(TASK_PREFIX="sadeleştir: ", MAX_INPUT_LENGTH=256, MAX_TARGET_LENGTH=256,
                        SAYI_KORUMA_ESIGI=.98)
            ns = dict(np=np, pd=pd, re=re, json=json, math=math, Counter=Counter, veri=veri, CONFIG=ayar,
                      sayilar=sayilar, olumsuz=olumsuz, yerel=e5_secim.NLI(e5_secim.klasor()))
            for i in (4, 5, 6):
                kod = "".join(hucreler[i]["source"])
                if i == 6 and "nli = NLI()" not in kod:
                    raise ValueError("Yerel NLI çağrısı için defter değişikliği gerekiyor.")
                exec(compile(kod.replace("nli = NLI()", "nli = yerel"), f"hücre {i}", "exec"), ns)
            val = ns["val_ds"]
            if (len(ns["train_ds"]), len(val), len(ns["VAL_MODERN"])) != (3081, 436, 300):
                raise ValueError("E5 küme boyutları beklenenden farklı.")
            ids = ns["tokenizer"](ns["VAL_SRC"], padding=True, return_tensors="np")["input_ids"]
            r = ns["compute_metrics"](SimpleNamespace(predictions=ids, inputs=val["input_ids"], label_ids=val["labels"]))
            if r["sira_duzeltilen"] or r["uygun"] or not r["secim_skoru"] < 0 or r["ayni"] != 100:
                raise ValueError(f"Kopya deneyi başarısız {r}")
            print("Kopya deneyi başarılı", r)
        finally:
            sys.path.remove(str(veri))


if __name__ == "__main__":
    main()
