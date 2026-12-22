import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import eski_yeni_test_v2 as v  # noqa: E402


def _ciftler(rows):
    return pd.DataFrame([{"original": o, "simplified": s, "source": "x", "kanun_cifti": "551-6769"} for o, s in rows])


def test_tekil_kaynak_gorulen_ve_ayni_cumle_atilir():
    d = _ciftler([("Eski bir.", "Yeni bir."), ("Eski bir.", "Başka yeni."), ("Görülen eski.", "Yeni iki."),
                  ("Eski üç.", "Görülen yeni."), ("Aynı.", "Aynı."), ("Eski dört.", "Yeni dört.")])
    t = v.test_kumesi(d, gorulen={"Görülen eski.", "Görülen yeni."})
    assert t["original"].tolist() == ["Eski bir.", "Eski dört."]
    assert set(t["test_turu"]) == {v.TEST_TURU}


def test_temiz_bayragi_sayi_degisimine_gore():
    d = _ciftler([("Süre on gündür.", "Süre on beş gündür."), ("Süre otuz gündür.", "Süre 30 gündür.")])
    t = v.test_kumesi(d, gorulen=set())
    assert t["eski_yeni_temiz"].tolist() == [False, True]
