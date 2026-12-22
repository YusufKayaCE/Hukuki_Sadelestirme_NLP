import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import harici_zincir as z  # noqa: E402

E, H = True, False


@pytest.mark.parametrize("oy, beklenen", [
    ({2: E, 3: H, 4: E}, (True, "cogunluk(G2,G3,G4)")),
    ({2: H, 3: H, 4: E}, (False, "cogunluk(G2,G3,G4)")),
    ({3: E, 4: H}, (False, "G4")),                 # G3+G4: G4 karar verir
    ({4: E, 5: H}, (True, "G4")),                  # G5 yedek: G4 varken sayılmaz
    ({2: E, 3: H}, (False, "G2&G3")),
    ({3: E}, (True, "G3")),
    ({3: E, 5: H}, (True, "G3")),                  # G5 yedek: Gemini varken sayılmaz
    ({5: E}, (True, "G5")),
    ({5: H}, (False, "G5")),
    ({}, (None, "oysuz")),
])
def test_cerceve_karari(oy, beklenen):
    assert z.cerceve_karari(oy) == beklenen


def test_zincir_liste_ve_cerceve_birlikte(tmp_path):
    y = z.yollar(tmp_path)
    y["harici"].parent.mkdir(parents=True)
    h = pd.DataFrame(dict(kaynak_set="x", kaynak_id=[1, 2, 3, 4], kanun=6098, madde=[1, 2, 3, 4],
                          original=list("abcd"), simplified=list("ABCD"), deneme=1))
    h.to_csv(y["harici"], index=False)
    h.assign(liste=[True, False, True, True], liste_cevap="")[
        ["kaynak_id", "kanun", "madde", "original", "simplified", "liste_cevap", "liste"]].to_csv(y["liste"], index=False)
    pd.DataFrame(dict(kume="harici", id=["h00000", "h00001", "h00002"], karar=["EVET", "EVET", "HAYIR"])) \
        .to_csv(y["oylar"][4], index=False)
    pd.DataFrame(dict(kume=["harici", "kalibrasyon"], id=["h00003", "k0000"], karar=["EVET", "HAYIR"])) \
        .to_csv(y["oylar"][5], index=False)
    r = z.zincir(y)
    assert list(r["kabul"]) == [True, False, False, True]      # 2: liste reddi, 3: çerçeve reddi, 4: G5 tutulur
    assert list(r["karar_kaynagi"]) == ["G4", "G4", "G4", "G5"]
