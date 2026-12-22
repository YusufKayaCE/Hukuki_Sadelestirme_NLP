"""E1/E3'ün daha önce puanlanmış v3 çıktılarını yeniden denetle. Yeni bir kör test değildir."""
from pathlib import Path
import sys

import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.insan_degerlendirme_v3 import oku_formlar
from src import nli
from src.model import anlam_denetimi, anlam_uyarilari, dusen_ifadeler
from src.son_koruma import riskler


def olc(formlar, karsilastir):
    """Ortak adaylar bir kez sayılır. Herhangi bir hakemin düşük puanı önceliklidir."""
    if formlar.degerlendirici.nunique() != 2:
        raise ValueError("Tarihsel karşılaştırma iki değerlendirme formu gerektirir.")
    gruplar = formlar.groupby(["no", "kaynak", "aday"], as_index=False).anlam.min()
    sonuc = []
    for r in gruplar.itertuples():
        a, b = r.kaynak, r.aday
        if a.strip() == b.strip():
            continue
        ret = bool(anlam_denetimi(a, b) or riskler(a, b))
        uyari = bool(anlam_uyarilari(a, b))
        fark = nli.riskli(karsilastir(a, b))
        dusen = bool(dusen_ifadeler(a, b))
        sonuc.append(dict(anlam=r.anlam, adet=1, ret=ret, uyari=uyari, nli=fark,
                          ret_veya_nli=ret or fark, dusen=dusen, herhangi=ret or uyari or fark or dusen))
    return pd.DataFrame(sonuc).groupby("anlam").sum()


if __name__ == "__main__":
    print(olc(oku_formlar(), nli.yerel_nli()).to_string())
