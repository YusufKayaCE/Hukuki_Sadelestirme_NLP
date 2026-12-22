"""Uygulamanın anlam kontrolleri, model ağırlıkları yüklenmeden sınanır."""
import pytest

from src import model


KAYNAK = "Yalnız zilyet başvurabilir."
ONERI = "Kişi başvurmak zorundadır."


class SabitModel:
    is_loaded = True

    def simplify_sentencewise(self, xs, **kwargs):
        return [ONERI if x == KAYNAK else x for x in xs]


@pytest.mark.parametrize("kaynak, hedef, beklenen", [
    ("Kiracı sözleşmeyi feshedebilir.", "Kiracı sözleşmeyi feshetmek zorundadır.", {"kip": ["izin"]}),
    ("Mahkeme karar verir.", "Mahkeme karar verebilir.", {"kip": ["izin_eklenmesi"]}),
    ("Süre en az 15 gündür.", "Süre en çok 15 gündür.", {"kapsam": ["en az"]}),
    ("İntifa hakkı saklıdır.", "Kullanma hakkı saklıdır.", {"terim": ["intifa"]}),
    ("Mahkeme süreyi uzatabilir.", "Mahkeme süreyi uzatmaya yetkilidir.", {}),
    ("Yalnız davacı resen başvurabilir.", "Sadece davacı kendiliğinden başvurabilir.", {}),
])
def test_uyari_turleri(kaynak, hedef, beklenen):
    assert model.anlam_uyarilari(kaynak, hedef) == beklenen


def test_birden_cok_risk_ve_cumle_ayrimi():
    h = model.HybridSimplifier(simplifier=SabitModel())
    sonuc = h.simplify("Karar kesindir. " + KAYNAK)
    ilk, ikinci = sonuc["sentence_details"]
    assert ilk["warnings"] == {}
    assert model.anlam_uyarilari(KAYNAK, ONERI) == {"kip": ["izin"], "kapsam": ["yalnız"], "terim": ["zilyet"]}
    assert ikinci["status"] == "korundu"
    assert "kip" in ikinci["reason"]
    assert sonuc["simplified_text"] == "Karar kesindir. " + KAYNAK


def test_reddedilen_oneriye_uyari_verilmez():
    m = SabitModel()
    m.simplify_sentencewise = lambda xs, **kwargs: ["Kişi 5 gün bekler."]
    d = model.HybridSimplifier(simplifier=m).simplify(KAYNAK)["sentence_details"][0]
    assert d["output"] == KAYNAK
    assert d["reason"] == "sayı değişti"
    assert d["warnings"] == {}


def test_filtreler_yuklenemezse_kaynak_korunur(monkeypatch):
    monkeypatch.setattr(model, "_filtreler", None)
    d = model.HybridSimplifier(simplifier=SabitModel()).simplify(KAYNAK)["sentence_details"][0]
    assert d["status"] == "korundu"
    assert d["output"] == KAYNAK


def test_uyarilar_sonucta_ve_karsilastirmada_gorunur():
    from streamlit.testing.v1 import AppTest

    m = SabitModel()
    m.simplify_sentencewise = lambda xs, **kwargs: ["Kişi başvurabilir."]
    sonuc = model.HybridSimplifier(simplifier=m).simplify(KAYNAK)
    at = AppTest.from_file("app.py", default_timeout=30)
    for anahtar in ("simplified_text", "sentence_details"):
        at.session_state[anahtar] = sonuc[anahtar]
    at.session_state["is_fallback"] = False
    at.run()
    assert not at.exception
    uyari = next(w.value for w in at.warning if "1. cümle" in w.value)
    tablo = next(m.value for m in at.markdown if "<table class='fark-tablo'>" in m.value)
    for metin in ("Kapsam", "yalnız", "Hukuki terim", "zilyet"):
        assert metin in uyari and metin in tablo
