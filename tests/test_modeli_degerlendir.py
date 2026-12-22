"""modeli_degerlendir.py: uygulamanın modeli ölçülür, ham ve korumalı çıktı ayrı raporlanır."""
import pandas as pd
import pytest

from scripts import modeli_degerlendir as md
from src.model import AKTIF_MODEL, HybridSimplifier


class Sahte:
    is_loaded = True
    load_error = None

    def simplify_sentencewise(self, xs, **kwargs):
        return [x.replace("ödemez", "öder").replace("sona erdirilir", "bitirilir") for x in xs]


@pytest.fixture
def ortam(monkeypatch, tmp_path):
    pd.DataFrame({"original": ["Kiracı bedeli ödemez.", "Sözleşme sona erdirilir."],
                  "simplified": ["Kiracı kirayı ödemez.", "Sözleşme bitirilir."], "test_turu": "insan_modern"}
                 ).to_csv(tmp_path / "test_modern_insan.csv", index=False)
    pd.DataFrame({"original": ["Sözleşme sona erdirilir."], "simplified": ["Sözleşme bitirilir."]}
                 ).to_csv(tmp_path / "test_modern_insan_v2.csv", index=False)
    yollar = []

    def kur(model_name_or_path, dictionary_helper):
        yollar.append(model_name_or_path)
        return HybridSimplifier(simplifier=Sahte(), dictionary_helper=dictionary_helper)
    monkeypatch.setattr(md, "P", str(tmp_path))
    monkeypatch.setattr(md, "HybridSimplifier", kur)
    monkeypatch.setattr(md.os.path, "isdir", lambda p: True)
    return tmp_path, yollar


def test_varsayilan_model_uygulamadaki_modeldir_ve_korumali_cikti_ayridir(ortam):
    klasor, yollar = ortam
    t = md.main([]).set_index(["test", "sistem"])
    assert yollar[0].endswith(AKTIF_MODEL)
    assert set(t.index.get_level_values(0)) == {"insan_modern", "test_modern_insan_v2"}
    d = pd.read_csv(klasor / f"tahminler_{AKTIF_MODEL}_insan.csv", keep_default_na=False)
    ters = d[d.original == "Kiracı bedeli ödemez."].iloc[0]
    assert ters.ham == "Kiracı bedeli öder." and ters.korumali == ters.original and "olumsuz" in ters.neden
    assert t.loc[("insan_modern", "korumali"), "kaynakta_kalan_%"] == 50.0
    v2 = t.loc["test_modern_insan_v2"]["SARI"]
    assert v2["korumali"] == v2["(insan referansı)"] > v2["kopya"]
    md.main([])  # yeniden ölçüm eskisini silmez
    assert len(list(klasor.glob("tahminler_*"))) == 1  # aynı sonuç: kopya da gerekmez


def test_taban_modelsiz_calisir(ortam):
    t = md.main(["--sadece-taban", "--sinir", "1"])
    assert set(t.sistem) == {"kopya", "sozluk", "(insan referansı)"} and (t.cift == 1).all() and not ortam[1]
