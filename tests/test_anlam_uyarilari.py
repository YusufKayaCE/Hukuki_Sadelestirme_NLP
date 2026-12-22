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


def test_uyarilar_sonucta_ve_karsilastirmada_gorunur():
    from streamlit.testing.v1 import AppTest

    m = SabitModel()
    m.simplify_sentencewise = lambda xs, **kwargs: ["Kişi başvurabilir."]
    sonuc = model.HybridSimplifier(simplifier=m).simplify(KAYNAK)
    at = AppTest.from_file("app.py", default_timeout=30)
    at.session_state["sonuc"] = {**sonuc, "kaynak": "", "model": "deneme", "tamam": True, "metrics": None}
    at.run()
    assert not at.exception
    uyari = next(w.value for w in at.warning if "Cümle 1 ·" in w.value)
    tablo = next(m.proto.body for m in at.get("html") if "<table class='fark-tablo'>" in m.proto.body)
    for metin in ("Kapsam", "yalnız", "Hukuki terim", "zilyet"):
        assert metin in uyari and metin in tablo
